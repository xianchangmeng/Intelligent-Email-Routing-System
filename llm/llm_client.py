import json
import os
from typing import Dict, Any, List

from openai import OpenAI

# client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

ollama_base_url = "http://localhost:11434/v1"
ollama_client = OpenAI(base_url=ollama_base_url, api_key='ollama')


class LLMClient:
    """
    Thin wrapper around an LLM (OpenAI here) to:
    - classify emails (no manual labels)
    - generate an initial ruleset
    - refine rules based on misclassifications
    - propose a new symbolic rule for a given email+intent
    """

    def __init__(self, model: str = "mistral:latest"):
        self.model = model

    def _chat(self, system_prompt: str, user_prompt: str) -> str:
        resp = ollama_client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content

    # ----------------- 1) classify unlabeled emails -----------------

    def classify_email(self, email_text: str) -> Dict[str, Any]:
        system_prompt = (
            "You are an email intent classifier. "
            "You MUST respond with JSON only, no extra text."
        )
        user_prompt = f"""
Classify the following email into a concise intent/category.

Return JSON exactly like:
{{
  "intent": "<short_intent_name>",
  "route_to": "<department_route>",
  "confidence": <0.0-1.0>
}}

Email:
\"\"\"{email_text}\"\"\"
"""
        raw = self._chat(system_prompt, user_prompt)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # Fallback: try to extract JSON substring
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end != -1 and end > start:
                return json.loads(raw[start : end + 1])
            raise

    # ----------------- 2) generate full symbolic ruleset -----------------

    def generate_ruleset(self, examples_by_intent: Dict[str, Any]) -> Dict[str, Any]:
        """
        examples_by_intent: {
          "intent_name": [ { "subject": "...", "body": "...", "from": "...", "intent": "..." }, ...],
          ...
        }
        """
        system_prompt = """
You are an expert at creating deterministic symbolic rule systems for email routing.

You will receive labeled email examples grouped by intent.
You must infer a high-precision ruleset in this JSON schema:

{
  "fallback_route": "Inbox",
  "intents": [
    {
      "name": "<intent_name>",
      "route_to": "<route_name>",
      "patterns": {
        "must_include_any": [
          ["word1", "word2"],
          ["singleword"]
        ],
        "subject_keywords": [
          "keyword1",
          "keyword2"
        ],
        "sender_domain_boost": [
          "paypal.com",
          "billing@"
        ],
        "negative": [
          "phrase to block"
        ]
      }
    }
  ]
}

Semantics:
- must_include_any: list of word groups; at least ONE group must match.
- subject_keywords: if any substring appears in subject, add bonus score.
- sender_domain_boost: if substring appears in sender address, add bonus.
- negative: if any substring appears, reject this intent.

Rules must be:
- conservative (prioritize precision over recall),
- in lowercase English,
- intent names must come from the labels you see.
Return VALID JSON only.
"""
        user_payload = {"examples_by_intent": examples_by_intent}
        user_prompt = json.dumps(user_payload, indent=2)

        raw = self._chat(system_prompt, user_prompt)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end != -1 and end > start:
                return json.loads(raw[start : end + 1])
            raise

    # ----------------- 3) propose new rule for a single email -----------------

          # "patterns": {
          #   "must_include_any": [
          #     ["phrase one", "phrase two"]
          #   ],
          #   "subject_keywords": ["keyword"],
          #   "sender_domain_boost": ["domain.com"],
          #   "negative": ["block phrase"]
          # }
        #           Rules must follow these principles:
        # - all text lowercase
        # - include AT LEAST one entry in must_include_any
        # - also include subject keywords extracted from the email
        # - include negative patterns to avoid confusion with other intents if apparent
        # - include sender domain boost if the email sender is relevant
        # - MUST NOT introduce new or unknown keys
        # - MUST match EXACTLY the schema used in rules.json

        # Return VALID JSON only.
       

    def propose_rule_for_email(self, email_text: str, intent: str) -> Dict[str, Any]:
        system_prompt = """
        You are a symbolic rule improvement assistant.

        When given an email and its correct intent, generate ONE ruleset snippet
        that fits EXACTLY into the global rules.json schema.

        You must output JSON of the following form:

        {
          "intent": "<intent_name>",
          "route_to": "<route_name>",
          "patterns": {
            "must_include_any": [
              ["word1", "word2"],
              ["singleword"]
            ],
            "subject_keywords": [
              "keyword1",
              "keyword2"
            ],
            "sender_domain_boost": [
              "paypal.com",
              "billing@"
            ],
            "negative": [
              "phrase to block"
            ]
          }
        }

        Semantics:
        - must_include_any: list of word groups; at least ONE group must match.
        - subject_keywords: if any substring appears in subject, add bonus score.
        - sender_domain_boost: if substring appears in sender address, add bonus.
        - negative: if any substring appears, reject this intent.

        Rules must be:
        - conservative (prioritize precision over recall),
        - in lowercase English,
        - intent names must come from the labels you see.
        Return VALID JSON only.
        """

        user_prompt = f"""
Intent: {intent}

Email:
\"\"\"{email_text}\"\"\"
"""
        raw = self._chat(system_prompt, user_prompt)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end != -1 and end > start:
                return json.loads(raw[start : end + 1])
            raise

    # ----------------- 4) refine ruleset based on candidate rules -----------------

    def refine_rules(
        self,
        current_rules: Dict[str, Any],
        candidate_rules: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        current_rules: rules.json
        candidate_rules: list of {
          "email": {...},
          "intent": "intent_name",
          "suggested_rule": {...}
        }
        """
        system_prompt = """
You are refining a symbolic ruleset for email routing.

You will receive:
- current rules.json
- a list of candidate rule additions (each tied to an email+intent)

Goal:
- Merge helpful candidate rules into the rules.json.
- Do NOT change the overall schema.
- Try to avoid rule bloat (merge similar rules; remove duplicates).
- Keep rules conservative and interpretable.

Return the NEW rules.json as VALID JSON only.
"""
        payload = {
            "current_rules": current_rules,
            "candidate_rules": candidate_rules,
        }
        user_prompt = json.dumps(payload, indent=2)

        raw = self._chat(system_prompt, user_prompt)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end != -1 and end > start:
                return json.loads(raw[start : end + 1])
            raise