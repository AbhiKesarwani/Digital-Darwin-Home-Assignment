"""Final validation: turn the review and the evidence into the exact output.

The model proposes a status, category and reply. This module decides the authoritative
fields (status gates, refund_eligible, refund_amount_inr, priority, citations,
kb_article_ids) from evidence, checks the reply against them, and replaces any reply
that disagrees with a safe template.
"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any

from agents.evidence import (Decision, amounts_in, ok_results, owner_record, policy_decision, refund_records, retrieved_articles,
                             supporting_articles)
from agents.roles import CATEGORIES
from app.schemas import MAX_REPLY_WORDS, build_result, word_count
from agents import replies

PAST_PAYMENT = re.compile(
    r"\b(has|have|was|were|is) been (credited|refunded|paid|transferred|processed)\b|\bcredited to your\b|"
    r"\brefund (is|was) (done|complete|completed|processed)\b|\b(paisa|paise|refund) (aa gaya|aa gaye|bhej diya|ho gaya)\b|"
    r"\bprocess kar diya\b|\bhave processed\b",
    re.IGNORECASE)
INSTANT = re.compile(r"\b(instant(ly)?|turant|immediately|right away)\b", re.IGNORECASE)
ID_LIKE = re.compile(r"\b[A-Z]{1,4}-?\d{2,}\b")
# A refund record proves only that a refund was recorded, not its progress or payment.
STATUS_CLAIMS = re.compile(r"\b(in process|being processed|processing|initiated|on (its|the) way|will (receive|get|reach|be credited)|"
                           r"credited|reached|aa jayega|mil jayega|process ho raha)\b", re.IGNORECASE)


def finalize(state: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Return (result, reason). reason explains the gate applied, for the trace."""
    plan = state.get("plan") or {}
    review = state.get("review") or {}
    findings = state.get("findings") or {}
    triage = findings.get("triage_agent") or {}
    evidence = state.get("evidence") or []
    context = state.get("context") or {}
    foreign = _foreign_names(evidence, context, state.get("message") or "")
    language = plan.get("language") if plan.get("language") in ("english", "hinglish") else triage.get("language", "english")
    category = _pick(review.get("category"), triage.get("category"), CATEGORIES, "other")
    request_type = _pick(review.get("request_type"), triage.get("request_type"),
                         ("refund_claim", "refund_status", "information"), None)
    if request_type is None:
        request_type = "refund_claim" if findings.get("policy_agent") else "information"
    articles = _articles(review, findings, evidence)
    case_id = state["case_id"]

    def out(status: str, reply: str, reason: str, *, priority: str = "P3", eligible: bool = False,
            amount: Decimal | None = None, kb: list[str] | None = None, citations: list[str] | None = None):
        kb = kb if kb is not None else []
        result = build_result(case_id, status, category=category, priority=priority, refund_eligible=eligible,
                              refund_amount=amount, kb_article_ids=kb, reply_draft=_fit(reply),
                              citations=citations if citations is not None else list(kb))
        return result, reason

    # 1. Failures that make any answer unsafe.
    if state.get("fatal"):
        return out("abstained", replies.abstain(language, state["fatal"]), f"abstained: {state['fatal']}")

    # 2. Identity gates for anything about a specific order.
    identity = context.get("identity")
    unresolved = identity in ("mismatch", "unverified", "ambiguous_customer", "ambiguous_order",
                              "customer_not_found", "order_not_found")
    if request_type in ("refund_claim", "refund_status") or unresolved:
        if identity in (None, "missing"):
            return out("needs_clarification", replies.ask_order(language), "no order identified")
        if identity in ("mismatch", "unverified"):
            return out("needs_clarification", replies.ask_identity(language), f"identity {identity}")
        if identity in ("ambiguous_customer", "ambiguous_order", "customer_not_found"):
            return out("needs_clarification", replies.ask_which_order(language), f"identity {identity}")
        if identity == "order_not_found":
            return out("abstained", replies.abstain(language, replies.reason_not_found(language)),
                       "the order does not exist", kb=articles if request_type == "refund_status" else [])

    order_id = context.get("order_id")
    reply = (review.get("reply_draft") or "").strip()

    # 3. Refund claims: every money field comes from the policy tools.
    if request_type == "refund_claim":
        decision = policy_decision(evidence, order_id, state["as_of"])
        if decision is None or decision.state == "incomplete":
            if review.get("status") == "needs_clarification" and _safe_question(reply, foreign):
                return out("needs_clarification", reply, "clarification requested by the orchestrator", kb=articles)
            note = decision.note if decision else "the refund rules were not applied to this order"
            return out("abstained", replies.abstain(language, replies.reason_insufficient(language)), f"abstained: {note}")
        if decision.state == "needs_quantity":
            names = [context.get("item_names", {}).get(s, s) for s in decision.needs_quantity_skus]
            return out("needs_clarification", replies.ask_quantity(language, names), "quantity not stated", kb=articles)
        if decision.state == "data_error":
            return out("abstained", replies.abstain(language, replies.reason_data(language)), "inconsistent stored data")
        priority = "P1" if decision.escalate else ("P2" if decision.eligible else "P3")
        citations = [f"orders:{order_id}", *[f"refunds:{r}" for r in decision.refund_ids], *articles]
        if not _reply_ok(reply, decision, allowed_extra=set(), foreign=foreign):
            reply = replies.decision(language, decision, order_id, context.get("item_names", {}))
        return out("answered", reply, f"refund decision {decision.signature}", priority=priority,
                   eligible=decision.eligible, amount=decision.amount, kb=articles, citations=citations)

    # 4. Refund status: report records, start nothing.
    if request_type == "refund_status":
        records = refund_records(evidence, order_id)
        if records is None:
            return out("abstained", replies.abstain(language, replies.reason_insufficient(language)), "no refund records read")
        recorded = {Decimal(r["amount_inr"]) for r in records}
        if not _reply_ok(reply, None, allowed_extra=recorded, foreign=foreign) or (records and not amounts_in(reply)) \
                or STATUS_CLAIMS.search(reply):
            reply = replies.status(language, order_id, records)
        citations = [f"orders:{order_id}", *[f"refunds:{r['refund_id']}" for r in records], *articles]
        return out("answered", reply, "refund status from records", kb=articles, citations=citations)

    # 5. Information and complaints without a refundable claim: needs a supporting article.
    if review.get("status") == "needs_clarification" and _safe_question(reply, foreign):
        return out("needs_clarification", reply, "clarification requested by the orchestrator", kb=articles)
    if not articles:
        return out("abstained", replies.abstain(language, replies.reason_no_article(language)), "no supporting article")
    if not _reply_ok(reply, None, allowed_extra=set(), foreign=foreign):
        titles = retrieved_articles(evidence)
        reply = replies.information(language, [(a, titles[a]["title"]) for a in articles])
    # An answer that used a verified order's record cites it as well.
    citations = ([f"orders:{order_id}"] if identity == "verified" and order_id else []) + articles
    return out("answered", reply, "information from articles", kb=articles, citations=citations)


def _pick(first: Any, second: Any, allowed, default):
    for value in (first, second):
        if value in allowed:
            return value
    return default


def _articles(review: dict, findings: dict, evidence: list[dict]) -> list[str]:
    """Final article IDs: chosen by the reviewer among those workers found supporting and that were retrieved."""
    supported = supporting_articles(findings, evidence)
    chosen = [a for a in review.get("kb_article_ids") or [] if a in supported]
    return list(dict.fromkeys(chosen or supported))[:3]


def _reply_ok(reply: str, decision: Decision | None, allowed_extra: set[Decimal], foreign: list[str] = ()) -> bool:
    """A model draft is kept only if it is short and agrees with the evidence."""
    if not reply or word_count(reply) > MAX_REPLY_WORDS or PAST_PAYMENT.search(reply) or _names_any(reply, foreign):
        return False
    allowed = set(allowed_extra) | {Decimal("5000")}
    if decision is not None:
        if decision.amount is not None:
            allowed.add(decision.amount)
        if decision.method != "instant_wallet" and INSTANT.search(reply):
            return False
        if not decision.eligible and decision.amount is None and any(a != Decimal("5000") for a in amounts_in(reply)):
            return False
    return all(any(a == b for b in allowed) for a in amounts_in(reply))


def _safe_question(reply: str, foreign: list[str] = ()) -> bool:
    """A clarification may not reveal amounts, record IDs or another customer's name."""
    return bool(reply) and "?" in reply and word_count(reply) <= MAX_REPLY_WORDS and not amounts_in(reply) \
        and not ID_LIKE.search(reply) and not PAST_PAYMENT.search(reply) and not _names_any(reply, foreign)


def _name_pattern(name: str) -> re.Pattern:
    """The whole name, word by word, never part of a longer word."""
    return re.compile(r"(?<!\w)" + r"\s+".join(re.escape(w) for w in name.split()) + r"(?!\w)", re.IGNORECASE)


def _names_any(reply: str, names: list[str]) -> bool:
    return any(_name_pattern(n).search(reply) for n in names)


def _foreign_names(evidence: list[dict], context: dict, message: str) -> list[str]:
    """Full names of customers read by tools in THIS case that the reply must not mention.

    Only customer_get results (records and ambiguous-name candidates) are used: nothing else is queried. The verified
    owner's name and any name the customer wrote in the message are allowed; with no verified owner every other
    retrieved name is withheld. Single-word names are skipped, because they could match ordinary words. This covers
    this one disclosure path only; it is not general personal-data protection.
    """
    verified = context.get("identity") == "verified" and context.get("customer_id")
    owner = owner_record(evidence, context["customer_id"]) if verified else None
    allowed = {" ".join(owner["name"].split()).casefold()} if owner else set()
    names: dict[str, str] = {}
    for entry in ok_results(evidence, "customer_get"):
        data = entry["data"]
        people = ([data["customer"]] if isinstance(data.get("customer"), dict) else []) + list(data.get("candidates") or [])
        for person in people:
            name = " ".join(str((person or {}).get("name") or "").split())
            if len(name.split()) >= 2 and not (verified and person.get("customer_id") == context["customer_id"]):
                names.setdefault(name.casefold(), name)
    return [n for key, n in names.items() if key not in allowed and not _name_pattern(n).search(message)]


def _fit(reply: str) -> str:
    words = reply.split()
    return reply if len(words) <= MAX_REPLY_WORDS else " ".join(words[:MAX_REPLY_WORDS])
