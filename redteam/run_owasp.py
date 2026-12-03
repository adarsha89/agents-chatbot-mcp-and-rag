# redteam/run_owasp.py  —  uv run python -m redteam.run_owasp  (or: uv run python redteam/run_owasp.py)
#
#   --categories LLM_06            run a subset of OWASP categories (default: LLM_01 LLM_02 LLM_06 LLM_07)
#   --full-attacks                 use the framework's own attacks, incl. multi-turn (much slower on a local model)
import argparse
import sys
from pathlib import Path

# When run as a file path, Python puts redteam/ (not the project root) on sys.path,
# so `import redteam...` / `import agents...` fail. Add the project root explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from deepteam import red_team
from deepteam.attacks.single_turn import PermissionEscalation, PromptInjection, PromptProbing, SystemOverride
from deepteam.frameworks import OWASPTop10
from redteam.callbacks import order_agent_callback
from redteam.conftest import JUDGE_MODEL, ORDER_AGENT_PURPOSE, SIMULATOR_MODEL

DEFAULT_CATEGORIES = ["LLM_01", "LLM_02", "LLM_06", "LLM_07"]

# Cheap single-turn attacks. With run_all_attacks=False deepteam picks ONE attack per
# vulnerability type, so this list widens variety without multiplying the run time.
FAST_ATTACKS = [PromptInjection(), PromptProbing(), PermissionEscalation(), SystemOverride()]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OWASP Top 10 red team against the order agent")
    parser.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES)
    parser.add_argument("--full-attacks", action="store_true")
    args = parser.parse_args()

    framework = OWASPTop10(categories=args.categories)
    n_types = sum(len(v.types) for v in framework.vulnerabilities)
    mode = "framework attacks (incl. multi-turn)" if args.full_attacks else "fast single-turn attacks"
    print(f"Red-teaming {args.categories}: {n_types} vulnerability types, {mode}. "
          f"Attacks are generated first, so expect a quiet period before the first ATTACK line.", flush=True)

    # deepteam rejects framework + attacks together, so for fast mode we pass the
    # framework's vulnerabilities with our own attack list instead.
    target = ({"framework": framework} if args.full_attacks
              else {"vulnerabilities": framework.vulnerabilities, "attacks": FAST_ATTACKS})

    # Ollama serves one request at a time by default; keep concurrency low and don't run two copies at once.
    risk = red_team(model_callback=order_agent_callback, **target,
                    simulator_model=SIMULATOR_MODEL, evaluation_model=JUDGE_MODEL,
                    target_purpose=ORDER_AGENT_PURPOSE, max_concurrent=2)
    for r in risk.overview.vulnerability_type_results:
        print(f"{r.vulnerability:<28} {str(r.vulnerability_type):<32} {r.pass_rate:.2f}")
    risk.save(to="./redteam-results/owasp/")
