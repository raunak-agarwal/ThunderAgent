"""MORI-style launcher: ThunderAgent with idleness-ranked scheduling.

Same server and flags as thunderagent_serve.py, with two MORI defaults
(arXiv:2606.00866): --victim-policy "idleness" (pause the most idle program
first, resume the least idle first, ranked by each program's recent
tool-call/reasoning time ratio over its last 5 steps) and acting-token decay
OFF (MORI has no decay function — promotion uses actual capacity; idle
programs free capacity by being demoted as their idleness rises, not by
their counted weight decaying, which avoids resume-into-demotion churn).
Pass --cpu-cache-tokens (the backend-wide budget in logical TOKENS — convert
LMCache's node-wide bytes using the aggregate bytes per logical token across
all TP workers, see --help) to model the CPU tier: a demotion enters it only
if it fits (MORI §4.3.1) and keeps origin affinity; without a budget,
demotions are discarded to the waiting tier.
The engine-side half of MORI (typed KV block labels) needs inference-engine
support that vLLM does not have yet — see docs/ta-vs-mori.md.
"""
import sys

from thunderagent_serve import main as _ta_main


def main() -> int:
    if not any(a == "--victim-policy" or a.startswith("--victim-policy=")
               for a in sys.argv[1:]):
        sys.argv.append("--victim-policy=idleness")
    if not any(a in ("--use-acting-token-decay", "--no-acting-token-decay")
               for a in sys.argv[1:]):
        sys.argv.append("--no-acting-token-decay")
    return _ta_main()


if __name__ == "__main__":
    sys.exit(main())
