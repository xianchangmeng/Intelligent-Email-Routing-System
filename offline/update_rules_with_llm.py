"""
Periodically refine rules.json using candidate rules logged during runtime.

Run:
    python -m offline.update_rules_with_llm
"""

import json
from pathlib import Path

from llm.llm_client import LLMClient

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RULES = DATA_DIR / "rules.json"
CANDIDATES = DATA_DIR / "candidate_rules.jsonl"


def update_rules():
    llm = LLMClient()

    with open(RULES, "r", encoding="utf-8") as f:
        current_rules = json.load(f)

    candidates = []
    with open(CANDIDATES, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            candidates.append(json.loads(line))

    if not candidates:
        print("No candidate rules to process.")
        return

    refined = llm.refine_rules(current_rules, candidates)

    with open(RULES, "w", encoding="utf-8") as f:
        json.dump(refined, f, indent=2)

    # Clear candidate rules
    open(CANDIDATES, "w").close()

    print("Rules updated and candidate_rules.jsonl cleared.")


if __name__ == "__main__":
    update_rules()