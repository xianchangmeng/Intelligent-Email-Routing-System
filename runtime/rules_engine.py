import re
from collections import Counter
from typing import Dict, List, Any, Optional


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text: str) -> List[str]:
    # Still useful for keyword-only matching
    return re.findall(r"[a-z0-9@.']+", text.lower())


def preprocess_email(email: Dict[str, str]) -> Dict[str, Any]:
    subject = normalize(email.get("subject", ""))
    body = normalize(email.get("body", ""))
    sender = email.get("from", "").lower()

    tokens_subject = tokenize(subject)
    tokens_body = tokenize(body)
    token_counts = Counter(tokens_subject + tokens_body)

    full_text = (subject + " " + body).lower()

    return {
        "subject": subject,
        "body": body,
        "full_text": full_text,
        "sender": sender,
        "tokens_subject": tokens_subject,
        "tokens_body": tokens_body,
        "token_counts": token_counts,
    }


# ---------------------------------------------------------
# NEW PHRASE MATCHING LOGIC
# ---------------------------------------------------------

def phrase_match(text: str, phrase: str) -> bool:
    """True if phrase (multi-word allowed) is substring of text."""
    phrase = phrase.lower().strip()
    return phrase in text


def score_phrase_group(text: str, phrases: List[str]) -> float:
    """Return a fractional score for group: matches / total."""
    if not phrases:
        return 0.0

    matches = sum(1 for p in phrases if phrase_match(text, p))
    return matches / len(phrases)  # 0.0 ~ 1.0


def phrase_group_any(text: str, groups: List[List[str]]) -> bool:
    """True if ANY group gets at least one phrase match."""
    for group in groups:
        if score_phrase_group(text, group) > 0:
            return True
    return False


# ---------------------------------------------------------
# SYMBOLIC INTENT SCORE
# ---------------------------------------------------------

def score_intent(intent: Dict[str, Any], prep: Dict[str, Any]) -> Optional[float]:
    patterns = intent.get("patterns", {})
    full_text = prep["full_text"]
    subject = prep["subject"]

    score = 0.0

    # 1. must_include_any phrase groups
    groups = patterns.get("must_include_any", [])
    if groups:
        # Check if ANY group partially matches
        if not phrase_group_any(full_text, groups):
            return None  # fails must-include-any condition

        # Score each group more finely
        for group in groups:
            score += score_phrase_group(full_text, group) * 10.0

    # 2. subject_keywords (still exact substring)
    for kw in patterns.get("subject_keywords", []):
        if kw.lower() in subject:
            score += 3.0

    # 3. sender domain boost
    sender = prep["sender"]
    for dom in patterns.get("sender_domain_boost", []):
        if sender.endswith("@" + dom) or dom in sender:
            score += 2.0

    # 4. negative phrase check
    for neg in patterns.get("negative", []):
        if phrase_match(full_text, neg):
            return None  # invalidate intent

    return score


def score_intent_for_all(intents, prep):
    scores: Dict[str, float] = {}
    for intent in intents:
        name = intent["name"]
        s = score_intent(intent, prep)
        if s is not None:
            scores[name] = s
    return scores