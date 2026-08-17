"""MORI-style launcher: ThunderAgent with idleness-ranked scheduling.

Same server and flags as thunderagent_serve.py, with two MORI defaults
(arXiv:2606.00866): --victim-policy "idleness" (pause the most idle program
first, resume the least idle first, ranked by each program's recent
tool-call/reasoning time ratio over its last 5 steps) and acting-token decay
OFF (MORI has no decay function — promotion uses actual capacity; idle
programs free capacity by being demoted as their idleness rises, not by
their counted weight decaying, which avoids resume-into-demotion churn).
Pass --cpu-cache-tokens (set to LMCache's max_local_cpu_size) to bound the
modeled CPU tier: demoted programs keep origin affinity while within budget,
older ones spill to the discarded waiting tier.
The engine-side half of MORI (typed KV block labels) needs inference-engine
support that vLLM does not have yet — see docs/ta-vs-mori.md.
"""
import sys

from thunderagent_serve import main

if __name__ == "__main__":
    if not any(a == "--victim-policy" or a.startswith("--victim-policy=")
               for a in sys.argv[1:]):
        sys.argv.append("--victim-policy=idleness")
    if not any(a in ("--use-acting-token-decay", "--no-acting-token-decay")
               for a in sys.argv[1:]):
        sys.argv.append("--no-acting-token-decay")
    sys.exit(main())
