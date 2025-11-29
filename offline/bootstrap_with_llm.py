"""
Bootstrap pipeline:
1) Read data/unlabeled_emails.jsonl
2) Ask LLM for intents (no manual labels)
3) Save data/labeled_emails.jsonl
4) Ask LLM to generate symbolic rules → data/rules.json
"""

import json
from collections import defaultdict
from pathlib import Path

from llm.llm_client import LLMClient

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UNLABELED = DATA_DIR / "unlabeled_emails.jsonl"
LABELED = DATA_DIR / "labeled_emails.jsonl"
RULES = DATA_DIR / "rules.json"


def bootstrap(max_per_intent_for_rules: int = 50):
    llm = LLMClient()

    examples_by_intent = defaultdict(list)

    with open(UNLABELED, "r", encoding="utf-8") as f_in, open(
        LABELED, "w", encoding="utf-8"
    ) as f_out:
        for line in f_in:
            email = json.loads(line)
            text = email.get("subject", "") + "\n" + email.get("body", "")
            cls = llm.classify_email(text)
            intent = cls["intent"]
            email["intent"] = intent
            print(json.dumps(email), file=f_out)
            if len(examples_by_intent[intent]) < max_per_intent_for_rules:
                examples_by_intent[intent].append(email)

    # Now generate ruleset
    rules = llm.generate_ruleset(examples_by_intent)

    with open(RULES, "w", encoding="utf-8") as f:
        json.dump(rules, f, indent=2)

    print("Bootstrapping done.")
    print(f"- Labeled emails written to {LABELED}")
    print(f"- Ruleset written to {RULES}")


if __name__ == "__main__":
    bootstrap()