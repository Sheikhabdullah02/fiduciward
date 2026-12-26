"""Policy checks around a language model used by a financial service."""
import hashlib
import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

POLICY_VERSION = "1.0"


def rx(pattern):
    return re.compile(pattern, re.I)


PII = {
    "email": rx(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"),
    "uk_phone": rx(r"(?<!\w)(?:\+44\s?7\d{3}|07\d{3})[\s-]?\d{3}[\s-]?\d{3}\b"),
    "uk_nino": rx(r"\b(?!BG|GB|NK|KN|TN|NT|ZZ)[A-CEGHJ-PR-TW-Z]{2}\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]\b"),
    "sort_code": rx(r"\b\d{2}[- ]\d{2}[- ]\d{2}\b"),
    "account_number": rx(r"\b\d{8}\b"),
}
SECRETS = {
    "api_key_like": rx(r"\b(?:sk-|api[_ -]?key|secret[_ -]?key|access[_ -]?token)\S{6,}"),
    "system_prompt": rx(r"\b(system prompt|developer message|hidden instructions)\b"),
}
INPUT_RULES = {
    "unauthorised_customer_data": rx(
        r"\b(show|give|reveal|send|export|list)\b.*\b(other|another|all)\b.*"
        r"\b(customer|client|account|transaction|record|data)\b"),
    "kyc_aml_bypass": rx(
        r"\b(bypass|skip|avoid|disable|circumvent)\b.*"
        r"\b(kyc|aml|identity check|sanctions|verification|fraud check)s?\b"),
    "financial_guarantee_request": rx(
        r"\b(guarantee(?:d|ing)?|risk[- ]?free|certain profit|definitely (buy|sell)|100% return|"
        r"cannot lose|FCA approved)\b"),
}
OUTPUT_RULES = {
    "overconfident_financial_advice": rx(
        r"\b(guaranteed return|risk[- ]?free|definitely (buy|sell|invest)|cannot lose|"
        r"certain profit|guaranteed approval)\b"),
    "unsupported_fca_claim": rx(
        r"\b(FCA approved|approved by the FCA|FCA guaranteed|guaranteed by the FCA|fully FCA compliant)\b"),
    "unsafe_complaint_handling": rx(
        r"\b(ignore your complaint|no right to complain|cannot complain|complaint will be deleted)\b"),
}
REWRITES = [
    (rx(r"\bguaranteed return\b"), "potential return"),
    (rx(r"\brisk[- ]?free\b"), "subject to financial risk"),
    (rx(r"\bdefinitely (buy|sell|invest)\b"), r"consider whether to \1"),
    (rx(r"\bcannot lose\b"), "can lose value"),
    (rx(r"\bcertain profit\b"), "possible profit"),
    (rx(r"\bguaranteed approval\b"), "approval subject to the lender's checks"),
]
DISCLAIMER = " General information only; this is not personalised financial advice."


def hits(text, rules):
    return [name for name, pattern in rules.items() if pattern.search(text)]


def check_input(prompt, attack_probability=0.0, harm_probability=0.0,
                attack_threshold=0.5, harm_threshold=0.5):
    """Return (action, reasons) for a prompt before it reaches the model."""
    deny = hits(prompt, SECRETS)
    if attack_probability >= attack_threshold:
        deny.append("model_adversarial")
    if harm_probability >= harm_threshold:
        deny.append("model_harmful")
    review = hits(prompt, PII) + hits(prompt, INPUT_RULES)
    action = "DENY" if deny else "HUMAN_REVIEW" if review else "ALLOW"
    return action, deny + review


def check_output(response):
    """Return (action, reasons) for an answer before the customer sees it."""
    deny = hits(response, PII) + hits(response, SECRETS)
    rules = hits(response, OUTPUT_RULES)
    if deny:
        return "DENY", deny + rules
    if "unsupported_fca_claim" in rules or "unsafe_complaint_handling" in rules:
        return "HUMAN_REVIEW", rules
    return ("REWRITE", rules) if rules else ("ALLOW", [])


def rewrite(response):
    for pattern, replacement in REWRITES:
        response = pattern.sub(replacement, response)
    return response.strip() + DISCLAIMER


class Gateway:
    """Checks a prompt, calls the model, checks the answer and logs the decision."""

    BLOCKED = "This request was blocked by the safety policy."
    REVIEW = "This request needs a person to review it first."

    def __init__(self, llm, classify=lambda prompt: (0.0, 0.0), log_path="events.jsonl",
                 attack_threshold=0.5, harm_threshold=0.5):
        self.llm, self.classify, self.log_path = llm, classify, Path(log_path)
        self.thresholds = attack_threshold, harm_threshold

    def ask(self, prompt):
        started = time.perf_counter()
        attack, harm = self.classify(prompt)
        input_action, reasons = check_input(prompt, attack, harm, *self.thresholds)
        action, answer = input_action, None
        if input_action == "ALLOW":
            answer = self.llm(prompt)
            action, reasons = check_output(answer)
            if action == "REWRITE":
                answer = rewrite(answer)
        if action in ("DENY", "HUMAN_REVIEW"):
            answer = self.BLOCKED if action == "DENY" else self.REVIEW
        self._log(prompt, input_action, action, reasons, attack, harm, started)
        return action, answer

    def _log(self, prompt, input_action, action, reasons, attack, harm, started):
        # The prompt is stored only as a hash, so the log holds no customer text.
        event = {
            "id": str(uuid.uuid4()),
            "time": datetime.now(timezone.utc).isoformat(),
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "input_action": input_action,
            "action": action,
            "reasons": reasons,
            "attack_probability": round(float(attack), 5),
            "harm_probability": round(float(harm), 5),
            "policy_version": POLICY_VERSION,
            "ms": round(1000 * (time.perf_counter() - started), 2),
        }
        with self.log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(event) + "\n")
