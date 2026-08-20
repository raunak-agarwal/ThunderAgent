"""Program state management."""
import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from ..profile.state import ProfileState

# Number of recent steps in the idleness window (MORI uses k=5).
IDLENESS_WINDOW_STEPS = 5


class ProgramStatus(Enum):
    """What the program is currently doing.
    
    REASONING: On GPU, running inference in vLLM
    ACTING: Off GPU, executing tool or waiting for next request
    """
    REASONING = "reasoning"
    ACTING = "acting"


class ProgramState(Enum):
    """Lifecycle state of a program.
    
    ACTIVE: Program is running normally
    PAUSED: Program is paused (waiting in queue)
    TERMINATED: Program has completed/been released
    """
    ACTIVE = "active"
    PAUSED = "paused"
    TERMINATED = "terminated"


@dataclass
class Program:
    """A single program (task) with its status and state."""
    program_id: str
    backend_url: Optional[str] = None  # Which backend this program is assigned to (None if paused/waiting)
    origin_backend: Optional[str] = None  # Backend URL before pause (for resume fallback)
    status: ProgramStatus = ProgramStatus.ACTING  # What the program is doing (reasoning/acting)
    state: ProgramState = ProgramState.ACTIVE  # Lifecycle state (active/paused/terminated)
    context_len: int = 0
    total_tokens: int = 0
    step_count: int = 0
    profile: Optional["ProfileState"] = None  # Profile timing data (when profiling enabled)
    waiting_event: Optional[asyncio.Event] = field(default=None, repr=False)  # Event to wait on when paused
    marked_for_pause: bool = False  # Mark REASONING program to pause when it becomes ACTING
    # Exact amount pledged to backend.future_paused_tokens when this program
    # was marked. total_tokens can change before the mark clears (authoritative
    # usage, streaming); subtracting the current value instead of this snapshot
    # leaves phantom pledged capacity that suppresses future marking.
    marked_tokens: int = 0
    # Exact per-request output headroom pledged with marked_tokens. Sibling
    # counts can change before the mark clears, so this is also snapshotted.
    marked_headroom_tokens: int = 0
    acting_since: Optional[float] = None  # time.time() when status changed to ACTING
    # Last time this program showed signs of life: request arrival, response
    # completion, or streaming token progress. Used by the idle-lease GC.
    last_activity: float = field(default_factory=time.time)
    # Number of requests currently in flight for this program. Programs whose
    # clients issue parallel LLM calls (subagents / tool fan-out sharing a
    # program_id) only transition to ACTING when this reaches 0 — while any
    # request is decoding the program is never a decay or pause candidate.
    # The counter also guards the idle lease and concurrent-arrival
    # accounting.
    in_flight: int = 0
    # Number of request coroutines currently blocked in _wait_for_resume for
    # this program. A cancelled waiter only releases the program when it is
    # the last one — releasing sets the shared waiting_event, which would
    # otherwise wake sibling waiters into a torn-down program.
    waiters: int = 0
    # Requests temporarily held behind another program's aged capacity
    # reservation. Kept separate from ``waiters`` so the last in-flight
    # sibling can still transition this program to ACTING and make its KV a
    # safe drain victim. It still counts as liveness for lease/release logic.
    reservation_waiters: int = 0
    # Request-scoped prompt accounting used by the opt-in output-reserve
    # safety mode. OpenCode can run independent primary/subagent conversations
    # under one program_id; their live KV footprints are additive, so each
    # admission keeps its own estimate until that exact request completes or
    # is cancelled. Keys are opaque objects supplied by the app/router.
    request_tokens: Dict[object, int] = field(default_factory=dict, repr=False)
    request_context_lens: Dict[object, int] = field(
        default_factory=dict, repr=False)
    # Largest exact usage among siblings that finished while another request
    # in the overlap group remains live.  Live prompts are summed, but
    # historical completed turns are max-folded so a continuous primary /
    # subagent overlap chain cannot make modeled occupancy grow forever.
    completed_branch_tokens: int = 0
    # Largest backend-reported usage among concurrent branches in the legacy
    # (output-reserve disabled) path. The request-scoped safety path above sums
    # live independent prompts instead; max-folding is retained only so R=0
    # remains behaviorally identical.
    branch_peak_tokens: int = 0
    # Set when the program is released while a request is still in flight:
    # release cannot cancel the backend-side request, so the KV it holds is
    # physically live until it finishes. The backend keeps a "retired"
    # capacity reservation (this snapshot) until the last in-flight request
    # finalizes — see MultiBackendRouter._finalize_retired_reservation.
    retired_backend: Optional[str] = None
    retired_tokens: int = 0
    # DIAGNOSTIC ONLY — never a capacity credit. The cached_tokens the engine
    # reported on this program's FIRST request: evidence that its prompt
    # deduplicated against something cached at that instant. It does not say
    # against WHAT (another tracked program, a released program's leftover
    # blocks, external LMCache), so subtracting it from capacity over-admits;
    # see the Capacity Check rationale in backend/state.py. Later steps'
    # cached_tokens are dominated by self-reuse and are ignored.
    shared_prefix_tokens: int = 0
    # Idleness tracking (MORI-style): completed [reasoning_s, acting_s] pairs
    # for the last IDLENESS_WINDOW_STEPS steps, plus the start of the current
    # reasoning interval (set when a request is forwarded, after any pause
    # wait, so scheduler-imposed queueing is excluded from completed windows).
    reasoning_since: Optional[float] = None
    step_windows: Deque[List[float]] = field(
        default_factory=lambda: deque(maxlen=IDLENESS_WINDOW_STEPS), repr=False)

    def idleness(self, now: Optional[float] = None) -> float:
        """Fraction of recent wall-clock time spent in tool calls (MORI's ι).

        0 = busy (mostly on-GPU reasoning), 1 = idle (mostly waiting on
        tools). The ongoing interval is included, so a long-running tool call
        raises the score as it runs and a dead program drifts toward 1.
        Time spent queued waiting for resume (waiting_event set) counts
        toward neither side — it is scheduler-imposed, not program behavior,
        and counting it as reasoning would make queued programs look busier
        the longer they wait. Programs with no history score 0 (treated as
        busy).
        """
        if now is None:
            now = time.time()
        windows = self.step_windows
        ongoing_reasoning = ongoing_acting = 0.0
        if self.status == ProgramStatus.ACTING and self.acting_since is not None:
            # The ongoing tool call is the acting half of the newest window
            # (filled in at the next arrival), not a new step.
            ongoing_acting = max(0.0, now - self.acting_since)
        elif (self.status == ProgramStatus.REASONING
                and self.reasoning_since is not None
                and self.waiting_event is None):
            ongoing_reasoning = max(0.0, now - self.reasoning_since)
            if len(windows) == IDLENESS_WINDOW_STEPS:
                # The ongoing step becomes a new entry on completion, pushing
                # out the oldest. Drop that oldest now too, or the window is
                # k+1 steps wide during reasoning and a stale entry (e.g. one
                # long-gone tool gap) can invert the victim ranking.
                windows = list(windows)[1:]
        reasoning = sum(w[0] for w in windows) + ongoing_reasoning
        acting = sum(w[1] for w in windows) + ongoing_acting
        total = reasoning + acting
        return acting / total if total > 0 else 0.0
