"""
Periodically merge candidate rules into rules.json.

Run:
    python -m offline.update_rules_with_llm
"""

import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RULES = DATA_DIR / "rules.json"
CANDIDATES = DATA_DIR / "candidate_rules.jsonl"


def load_jsonl(path: Path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def ensure_patterns(intent_obj):
    """Ensure all pattern lists exist."""
    patterns = intent_obj.setdefault("patterns", {})
    patterns.setdefault("must_include_any", [])
    patterns.setdefault("subject_keywords", [])
    patterns.setdefault("sender_domain_boost", [])
    patterns.setdefault("negative", [])
    return patterns


# def apply_candidate_rules(current_rules, candidates):
#     # Build quick lookup by intent name
#     intents_by_name = {i["name"]: i for i in current_rules.get("intents", [])}

#     for cand in candidates:
#         intent_name = cand.get("intent")
#         suggested = cand.get("suggested_rule") or {}
#         pattern_type = suggested.get("pattern_type")
#         tokens = suggested.get("tokens") or []

#         if not intent_name or not pattern_type or not tokens:
#             continue  # skip malformed candidate

#         # Get or create intent
#         if intent_name in intents_by_name:
#             intent = intents_by_name[intent_name]
#         else:
#             # Create a new intent with default routing = same as name
#             intent = {
#                 "name": intent_name,
#                 "route_to": intent_name,
#                 "patterns": {}
#             }
#             current_rules.setdefault("intents", []).append(intent)
#             intents_by_name[intent_name] = intent

#         patterns = ensure_patterns(intent)

#         # Map suggested pattern_type into our schema
#         if pattern_type == "must_include_any":
#             # tokens is a list of words; treat it as one group
#             if tokens not in patterns["must_include_any"]:
#                 patterns["must_include_any"].append(tokens)

#         elif pattern_type == "subject_keyword":
#             for t in tokens:
#                 t = t.lower()
#                 if t and t not in patterns["subject_keywords"]:
#                     patterns["subject_keywords"].append(t)

#         elif pattern_type == "sender_domain":
#             for t in tokens:
#                 t = t.lower()
#                 if t and t not in patterns["sender_domain_boost"]:
#                     patterns["sender_domain_boost"].append(t)

#         elif pattern_type == "negative":
#             for t in tokens:
#                 t = t.lower()
#                 if t and t not in patterns["negative"]:
#                     patterns["negative"].append(t)

#         # ignore unknown pattern types for now

#     return current_rules


def apply_candidate_rules(current_rules, candidates):
    intents_by_name = {i["name"]: i for i in current_rules.get("intents", [])}

    for cand in candidates:
        # suggested_rule is where patterns actually live
        suggested = cand.get("suggested_rule") or {}

        # prefer intent inside suggested_rule, fallback to top-level
        intent_name = suggested.get("intent") or cand.get("intent")
        route_to = suggested.get("route_to")
        new_patterns = suggested.get("patterns", {})

        if not intent_name or not new_patterns:
            continue

        # create intent if needed
        if intent_name not in intents_by_name:
            intent_obj = {
                "name": intent_name,
                "route_to": route_to,
                "patterns": {
                    "must_include_any": [],
                    "subject_keywords": [],
                    "sender_domain_boost": [],
                    "negative": []
                }
            }
            current_rules.setdefault("intents", []).append(intent_obj)
            intents_by_name[intent_name] = intent_obj

        intent_obj = intents_by_name[intent_name]
        patterns = intent_obj["patterns"]

        # merge lists
        for key in ["must_include_any", "subject_keywords", "sender_domain_boost", "negative"]:
            for item in new_patterns.get(key, []):
                if isinstance(item, list):
                    if item not in patterns[key]:
                        patterns[key].append(item)
                else:
                    if item not in patterns[key]:
                        patterns[key].append(item)

    return current_rules

def update_rules():
    with open(RULES, "r", encoding="utf-8") as f:
        current_rules = json.load(f)

    candidates = load_jsonl(CANDIDATES)

    if not candidates:
        print("No candidate rules to process.")
        return

    updated = apply_candidate_rules(current_rules, candidates)

    with open(RULES, "w", encoding="utf-8") as f:
        json.dump(updated, f, indent=2, ensure_ascii=False)

    # Clear candidate rules
    open(CANDIDATES, "w").close()

    print("Rules updated and candidate_rules.jsonl cleared.")


if __name__ == "__main__":
    update_rules()