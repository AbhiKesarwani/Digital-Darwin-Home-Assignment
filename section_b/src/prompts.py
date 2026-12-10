"""The single extraction prompt, shared by baseline evaluation, fine-tuning data formatting and prediction.

One definition => base and fine-tuned models see byte-identical prompts (fair comparison, EVALUATION_SPEC §3).
The prompt is derived from docs/ANNOTATION_GUIDELINES.md. It contains NO dataset examples (no leakage) and is
zero-shot. Changing SYSTEM_PROMPT changes PROMPT_VERSION's hash: any change must be tuned on validation only and
recorded in docs/DECISIONS.md.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from src.schema import INTENTS, OUTPUT_FIELDS, SENTIMENTS

PROMPT_VERSION = "extract-v1"

SYSTEM_PROMPT = (
    "You extract structured data from a customer's complaint or request about an online order. "
    "The message may be English or Hinglish (Hindi written in Roman script).\n"
    "Reply with ONE JSON object and nothing else (no explanation, no markdown) with exactly these six keys, in this order: "
    + ", ".join(OUTPUT_FIELDS) + ".\n"
    "- intent: one of " + ", ".join(INTENTS) + ". Choose the customer's primary problem, not the remedy they ask for. "
    "If the customer explicitly asks to cancel an order, use cancel_order. Money debited but the order was not placed is "
    "payment_issue. refund_status is only for the status of a refund that was already initiated or promised. "
    "A package that arrived but lacks an item is missing_item; an order that never arrived is late_delivery. "
    "Broken, leaking, expired, tampered or defective items are damaged_item; a different product, size, colour or someone "
    "else's parcel is wrong_item. Invoices, address changes, questions, praise and delivery-agent feedback are other.\n"
    "- sentiment: one of " + ", ".join(SENTIMENTS) + " (the customer's overall stance; a factual report without "
    "emotional language is neutral; thanks as a sign-off does not make a message positive).\n"
    "- order_id: the identifier of the order the message is about, copied exactly as written, without a leading '#'. "
    "Not phone numbers, tracking, refund or ticket ids. null if absent.\n"
    "- product_name: the product the problem is about, copied as written, without quantity or size words. For a wrong "
    "item, the product that was ordered. null if not named.\n"
    "- city: the customer's delivery city, copied as written. Not a warehouse, hub, relative's or travel city. null if absent.\n"
    "- amount_inr: the money amount the complaint is about (price paid, pending refund, or amount debited) as a JSON number "
    "without currency symbols or commas, not fees, coupons, cashback or wallet balances. null if absent.\n"
    "Use null for any entity not present in the message. Never invent values."
)


def prompt_sha256() -> str:
    return hashlib.sha256((PROMPT_VERSION + "\n" + SYSTEM_PROMPT).encode("utf-8")).hexdigest()


def build_messages(text: str) -> list[dict[str, str]]:
    """Chat messages for one customer message. Only the input text is ever used (never gold output)."""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]


def render_prompt(tokenizer: Any, text: str, enable_thinking: bool = False) -> str:
    """Official chat template, generation prompt appended, Qwen3 thinking switched via the template flag."""
    return tokenizer.apply_chat_template(build_messages(text), tokenize=False, add_generation_prompt=True,
                                         enable_thinking=enable_thinking)


def target_text(output: dict) -> str:
    """Canonical assistant completion for fine-tuning: json.dumps default separators, fixed six-key order, UTF-8 kept."""
    return json.dumps({k: output[k] for k in OUTPUT_FIELDS}, ensure_ascii=False)
