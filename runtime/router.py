import json
from pathlib import Path
from typing import Dict, Any, Optional

from .rules_engine import preprocess_email, score_intent_for_all
from .embedder import EmailEmbedder
from llm.llm_client import LLMClient

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RULES_PATH = DATA_DIR / "rules.json"
CENTROIDS_PATH = DATA_DIR / "centroids.json"
LABELED_PATH = DATA_DIR / "labeled_emails.jsonl"
CANDIDATES_PATH = DATA_DIR / "candidate_rules.jsonl"


class EmailRouter:
    def __init__(
        self,
        rules_path: Path = RULES_PATH,
        centroids_path: Path = CENTROIDS_PATH,
        min_score: float = 2.0,
        w_rule: float = 1.0,
        w_embed: float = 10.0,
    ) -> None:
        self.rules = json.load(open(rules_path, "r", encoding="utf-8"))
        self.intents = self.rules["intents"]
        self.fallback_route = self.rules.get("fallback_route", "Inbox")

        self.embedder = EmailEmbedder(centroids_path)
        self.llm = LLMClient()

        self.min_score = min_score
        self.w_rule = w_rule
        self.w_embed = w_embed

    # -------------------------------------------------------------------
    #  MULTI-CENTROID + SYMBOLIC HYBRID CLASSIFIER
    # -------------------------------------------------------------------
    def _symbolic_route(self, email: Dict[str, str]) -> Dict[str, Any]:
        prep = preprocess_email(email)
        rule_scores = score_intent_for_all(self.intents, prep)
        embed_vec = self.embedder.embed_preprocessed(prep)

        # compute similarity to ALL centroids
        embed_scores = {
            cname: float(embed_vec @ cen_vec)
            for cname, cen_vec in self.embedder.centroids.items()
        }

        best_intent = None
        best_score = -1e9

        for intent in self.intents:
            name = intent["name"]

            # symbolic rule score
            rs = rule_scores.get(name, 0.0)

            # embedding score: if centroid exists use it, else 0
            es = embed_scores.get(name, 0.0)

            score = self.w_rule * rs + self.w_embed * es

            if score > best_score:
                best_score = score
                best_intent = intent

        if best_intent is None:
            return {
                "route": self.fallback_route,
                "score": best_score,
                "intent": None,
            }

        return {
            "route": best_intent["route_to"],
            "score": best_score,
            "intent": best_intent["name"],
        }

    # -------------------------------------------------------------------
    #  MAIN ROUTER
    # -------------------------------------------------------------------
    def route_email(self, email: Dict[str, str]) -> Dict[str, Any]:
        """
        Returns:
        {
            "route": "...",
            "source": "symbolic" | "llm",
            "symbolic_score": float,
            "intent": "<intent_name>"
        }
        """
        sym = self._symbolic_route(email)

        # -------------------------------
        # SYMBOLIC DECISION
        # -------------------------------
        if sym["score"] >= self.min_score and sym["intent"] is not None:
            return {
                "route": sym["route"],
                "source": "symbolic",
                "symbolic_score": sym["score"],
                "intent": sym["intent"],
            }

        # -------------------------------
        # FALLBACK → LLM
        # -------------------------------
        text = email.get("subject", "") + "\n" + email.get("body", "")
        cls = self.llm.classify_email(text)
        intent = cls["intent"]
        conf = cls.get("confidence", 0.0)

        # Save LLM-labeled examples for centroid learning!
        with open(LABELED_PATH, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "subject": email["subject"],
                        "body": email["body"],
                        "from": email["from"],
                        "intent": intent,
                    }
                )
                + "\n"
            )

        # propose new rule from LLM
        suggested_rule = self.llm.propose_rule_for_email(text, intent)
        candidate_record = {
            "email": email,
            "intent": intent,
            "llm_confidence": conf,
            "suggested_rule": suggested_rule,
        }
        with open(CANDIDATES_PATH, "a", encoding="utf-8") as f:
            print(json.dumps(candidate_record), file=f)

        return {
            "route": intent,
            "source": "llm",
            "symbolic_score": sym["score"],
            "intent": intent,
        }


# import json
# from pathlib import Path
# from typing import Dict, Any, Optional

# from .rules_engine import preprocess_email, score_intent_for_all
# from .embedder import EmailEmbedder
# from llm.llm_client import LLMClient

# BASE_DIR = Path(__file__).resolve().parent.parent
# DATA_DIR = BASE_DIR / "data"
# RULES_PATH = DATA_DIR / "rules.json"
# CENTROIDS_PATH = DATA_DIR / "centroids.json"
# CANDIDATES_PATH = DATA_DIR / "candidate_rules.jsonl"


# class EmailRouter:
#     def __init__(
#         self,
#         rules_path: Path = RULES_PATH,
#         centroids_path: Path = CENTROIDS_PATH,
#         min_score: float = 2.0,
#         w_rule: float = .0,
#         w_embed: float = 1.0,
#     ) -> None:
#         self.rules = json.load(open(rules_path, "r", encoding="utf-8"))
#         self.intents = self.rules["intents"]
#         self.fallback_route = self.rules.get("fallback_route", "Inbox")

#         self.embedder = EmailEmbedder(centroids_path)
#         self.llm = LLMClient()

#         self.min_score = min_score
#         self.w_rule = w_rule
#         self.w_embed = w_embed

#     def _symbolic_route(self, email: Dict[str, str]) -> Dict[str, Any]:
#         prep = preprocess_email(email)
#         rule_scores = score_intent_for_all(self.intents, prep)
#         embed_vec = self.embedder.embed_preprocessed(prep)

#         best_intent: Optional[Dict[str, Any]] = None
#         best_score = -1e9

#         for intent in self.intents:
#             name = intent["name"]
#             rs = rule_scores.get(name, 0.0)
#             es = self.embedder.score_intent(name, embed_vec)
#             score = self.w_rule * rs + self.w_embed * es
#             if score > best_score:
#                 best_score = score
#                 best_intent = intent

#         if best_intent is None:
#             return {"route": self.fallback_route, "score": best_score, "intent": None}

#         return {
#             "route": best_intent["route_to"],
#             "score": best_score,
#             "intent": best_intent["name"],
#         }

#     def route_email(self, email: Dict[str, str]) -> Dict[str, Any]:
#         """
#         Returns:
#         {
#           "route": "...",
#           "source": "symbolic" | "llm",
#           "symbolic_score": float,
#           "intent": "<intent_name>"
#         }
#         """
#         sym = self._symbolic_route(email)
#         if sym["score"] >= self.min_score and sym["intent"] is not None:
#             return {
#                 "route": sym["route"],
#                 "source": "symbolic",
#                 "symbolic_score": sym["score"],
#                 "intent": sym["intent"],
#             }

#         # low confidence → ask LLM
#         text = email.get("subject", "") + "\n" + email.get("body", "")
#         cls = self.llm.classify_email(text)
#         intent = cls["intent"]

#         # propose new rule and log candidate
#         suggested_rule = self.llm.propose_rule_for_email(text, intent)
#         candidate_record = {
#             "email": email,
#             "intent": intent,
#             "llm_confidence": cls.get("confidence"),
#             "suggested_rule": suggested_rule,
#         }
#         with open(CANDIDATES_PATH, "a", encoding="utf-8") as f:
#             print(json.dumps(candidate_record), file=f)

#         return {
#             "route": intent,
#             "source": "llm",
#             "symbolic_score": sym["score"],
#             "intent": intent,
#         }