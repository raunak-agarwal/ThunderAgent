"""MORI-style launcher: ThunderAgent with idleness-ranked scheduling.

Same server and flags as thunderagent_serve.py, with --victim-policy
defaulting to "idleness" (MORI's router-side policy, arXiv:2606.00866):
pause the most idle program first, resume the least idle first, ranked by
each program's recent tool-call/reasoning time ratio over its last 5 steps.
The engine-side half of MORI (typed KV block labels) needs inference-engine
support that vLLM does not have yet — see docs/ta-vs-mori.md.
"""
import sys

from thunderagent_serve import main

if __name__ == "__main__":
    if not any(a == "--victim-policy" or a.startswith("--victim-policy=")
               for a in sys.argv[1:]):
        sys.argv.append("--victim-policy=idleness")
    sys.exit(main())
