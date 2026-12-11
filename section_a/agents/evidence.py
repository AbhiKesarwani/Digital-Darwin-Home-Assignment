"""Deterministic reading of the case evidence: identity, policy decision, records, articles.

Evidence is the list of tool results recorded in this case (agents/worker.py). Nothing
here calls a model or a tool: it only checks what the tools returned, so the
authoritative fields of the answer never depend on model text.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

POLICY_TOOLS = ("check_refund_eligibility", "compute_refund_amount", "escalation_check")


def _norm(text: Any) -> str:
    return " ".join(str(text).split()).casefold() if text else ""


def ok_results(evidence: list[dict], tool: str | None = None) -> list[dict]:
    """Successful protocol results (any tool status), oldest first."""
    return [e for e in evidence if e["ok"] and (tool is None or e["tool"] == tool)]


def claim_signature(items: Any) -> str:
    """Canonical form of a claim, so results for different claims are never combined."""
    if not items:
        return "WHOLE_ORDER"
    pairs = sorted((str(i.get("sku")), i.get("qty")) for i in items if isinstance(i, dict))
    return json.dumps(pairs)


# --- identity -----------------------------------------------------------------------

def order_record(evidence: list[dict], order_id: str) -> dict | None:
    for entry in reversed(ok_results(evidence, "order_get")):
        data = entry["data"]
        if data.get("status") == "ok" and data["order"]["order_id"] == order_id:
            return data["order"]
    return None


def order_lookup_failed(evidence: list[dict], order_id: str) -> bool:
    return any(e["data"].get("status") == "not_found" and e["args"].get("order_id") == order_id
               for e in ok_results(evidence, "order_get"))


def owner_record(evidence: list[dict], customer_id: str) -> dict | None:
    for entry in reversed(ok_results(evidence, "customer_get")):
        customer = entry["data"].get("customer")
        if entry["data"].get("status") == "ok" and customer and customer["customer_id"] == customer_id:
            return {**customer, "asked_name": entry["args"].get("name")}
    return None


def verify_identity(findings: dict, evidence: list[dict]) -> dict:
    """Check the account_agent's identity claim against the tool evidence.

    'verified' needs the order in the evidence and, when the message named a customer,
    an owner record that matches the name or ID. Anything weaker is downgraded.
    """
    reported = findings.get("identity") or "missing"
    order_id = (findings.get("order_id") or "").strip() or None
    claimed_name = findings.get("claimed_name")
    claimed_cid = findings.get("claimed_customer_id")
    context = {"identity": reported, "order_id": None, "customer_id": None, "claim_items": [],
               "whole_order": bool(findings.get("whole_order")), "note": "", "reported_identity": reported}
    # The evidence decides, not the label: if the order and the owner check are in the
    # evidence, verify them here whatever the agent reported (it may mislabel either way).
    # Only an ambiguity the agent saw (several customers or orders) is kept as reported.
    derivable = reported in ("verified", "mismatch", "missing")  # labels the evidence can confirm or correct
    if order_id is None and derivable:
        read = {e["data"]["order"]["order_id"] for e in ok_results(evidence, "order_get") if e["data"].get("status") == "ok"}
        order_id = read.pop() if len(read) == 1 else None  # the one order the agent actually read
    if order_id and derivable and order_record(evidence, order_id) is not None:
        reported = "verified"
    if reported != "verified":
        if order_id and order_lookup_failed(evidence, order_id) and reported in ("missing", "order_not_found"):
            context["identity"] = "order_not_found"
        context["reported_order_id"] = order_id
        return context
    order = order_record(evidence, order_id) if order_id else None
    if order is None:
        context["identity"] = "order_not_found" if order_id and order_lookup_failed(evidence, order_id) else "unverified"
        context["note"] = "order not present in the evidence"
        context["reported_order_id"] = order_id
        return context
    owner = order["customer_id"]
    if claimed_cid and _norm(claimed_cid) != _norm(owner):
        context.update(identity="mismatch", note="customer ID in the message is not the order owner")
        return context
    if claimed_name:
        record = owner_record(evidence, owner)
        if record is None:
            context.update(identity="unverified", note="owner record not checked against the name in the message")
            return context
        if _norm(record["name"]) != _norm(claimed_name) and record.get("name_matches") is not True:
            context.update(identity="mismatch", note="name in the message is not the order owner")
            return context
    skus = {item["sku"]: item for item in order["items"]}
    items = []
    for claim in findings.get("claim_items") or []:
        if isinstance(claim, dict) and claim.get("sku") in skus:
            qty = claim.get("qty")
            items.append({"sku": claim["sku"], "qty": qty if isinstance(qty, int) and not isinstance(qty, bool) else None})
    context.update(identity="verified", order_id=order["order_id"], customer_id=owner, claim_items=items,
                   item_names={sku: item["name"] for sku, item in skus.items()})
    return context


# --- policy decision ------------------------------------------------------------------

@dataclass
class Decision:
    state: str  # decided | needs_quantity | data_error | incomplete
    eligible: bool = False
    amount: Decimal | None = None
    escalate: bool = False
    reasons: list[str] = field(default_factory=list)
    method: str | None = None
    signature: str = ""
    lines: list[dict] = field(default_factory=list)
    refund_ids: list[str] = field(default_factory=list)  # refunds that support the decision
    needs_quantity_skus: list[str] = field(default_factory=list)
    note: str = ""


def policy_decision(evidence: list[dict], order_id: str, as_of_iso: str) -> Decision | None:
    """The decision for one order, built only from matching policy tool results.

    Eligibility, amount and escalation must share the order, the claim signature and
    as_of. Returns None when no policy tool was used for the order.
    """
    results = [e for e in ok_results(evidence) if e["tool"] in POLICY_TOOLS and e["args"].get("order_id") == order_id]
    if not results:
        return None
    latest = results[-1]["data"]
    if latest.get("status") == "needs_quantity":
        return Decision("needs_quantity", needs_quantity_skus=[latest.get("sku") or ""])
    if any(e["data"].get("status") == "data_error" for e in results):
        return Decision("data_error", note="stored data for the order is inconsistent")

    def usable(tool: str) -> dict[str, dict]:
        by_sig: dict[str, dict] = {}
        for e in results:
            data = e["data"]
            if e["tool"] == tool and data.get("status") == "ok" and _same_time(data.get("as_of"), as_of_iso):
                by_sig[claim_signature(e["args"].get("items"))] = data  # latest wins
        return by_sig

    compute, escalation, eligibility = usable("compute_refund_amount"), usable("escalation_check"), usable(
        "check_refund_eligibility")
    if compute:
        signature = _latest_signature(results, "compute_refund_amount")
        amount_data, esc = compute[signature], escalation.get(signature)
        if esc is None:
            return Decision("incomplete", signature=signature, note="escalation_check missing for this claim")
        eligible = bool(amount_data["eligible"])
        refund_ids = [r["refund_id"] for r in esc.get("recent_refunds", [])] if "repeat_refunds" in esc["reasons"] else []
        # Earlier refunds on the order are cited only when they changed this decision: they
        # capped the amount, or they stopped a whole-order claim from including the fee.
        affected = amount_data.get("capped_to_refundable") or (
            signature == "WHOLE_ORDER" and Decimal(amount_data["already_refunded_inr"]) > 0)
        refund_ids += [x.split(":", 1)[1] for x in amount_data.get("evidence", []) if x.startswith("refunds:") and affected]
        return Decision("decided", eligible=eligible,
                        amount=Decimal(amount_data["refund_amount_inr"]) if eligible else None,
                        escalate=bool(esc["escalate"]), reasons=list(esc["reasons"]), method=esc["refund_method"],
                        signature=signature, lines=amount_data["lines"], refund_ids=list(dict.fromkeys(refund_ids)))
    if eligibility:
        signature = _latest_signature(results, "check_refund_eligibility")
        check = eligibility[signature]
        if not check["any_eligible"]:
            esc = escalation.get(signature)
            return Decision("decided", eligible=False, escalate=bool(esc and esc["escalate"]),
                            reasons=list(esc["reasons"]) if esc else [], signature=signature, lines=check["items"],
                            note="" if esc else "escalation not checked for a refused claim")
        return Decision("incomplete", signature=signature, note="eligible lines but no amount computed")
    return Decision("incomplete", note="no successful policy result")


def _latest_signature(results: list[dict], tool: str) -> str:
    for e in reversed(results):
        if e["tool"] == tool and e["data"].get("status") == "ok":
            return claim_signature(e["args"].get("items"))
    return ""


def _same_time(value: Any, as_of_iso: str) -> bool:
    from services.policy import parse_timestamp

    try:
        return value is not None and parse_timestamp(str(value)) == parse_timestamp(as_of_iso)
    except ValueError:
        return False


# --- refund records and articles --------------------------------------------------------

def refund_records(evidence: list[dict], order_id: str) -> list[dict] | None:
    """Recorded refunds of one order, or None if no tool result covered the order."""
    found = None
    for entry in ok_results(evidence):
        data = entry["data"]
        if data.get("status") != "ok":
            continue
        if entry["tool"] == "order_get" and data["order"]["order_id"] == order_id:
            found = data["order"]["refunds"]
        elif entry["tool"] == "refunds_list" and (data.get("scope") == "order" and data.get("id") == order_id):
            found = data["refunds"]
        elif entry["tool"] == "refunds_list" and data.get("scope") == "customer" and not data.get("truncated"):
            found = [r for r in data["refunds"] if r["order_id"] == order_id] if found is None else found
    return found


def retrieved_articles(evidence: list[dict]) -> dict[str, dict]:
    """Articles seen in this case: id -> {title, fetched, snippet}."""
    seen: dict[str, dict] = {}
    for entry in ok_results(evidence):
        data = entry["data"]
        if entry["tool"] == "kb_search" and data.get("status") == "ok":
            for hit in data["results"]:
                seen.setdefault(hit["article_id"], {"title": hit["title"], "fetched": False, "snippet": hit["snippet"]})
        elif entry["tool"] == "kb_get_article" and data.get("status") == "ok":
            seen[data["article_id"]] = {"title": data["title"], "fetched": True,
                                        "snippet": data["text"][:200]}
    return seen


def supporting_articles(findings: dict[str, dict], evidence: list[dict]) -> list[str]:
    """Articles a worker declared supporting AND that were actually retrieved in this case."""
    seen = retrieved_articles(evidence)
    declared: list[str] = []
    for agent in ("triage_agent", "policy_agent"):
        for article_id in (findings.get(agent) or {}).get("supporting_article_ids") or []:
            if isinstance(article_id, str) and article_id in seen and article_id not in declared:
                declared.append(article_id)
    return declared


MONEY = re.compile(r"(?:₹|\brs\.?|\binr)\s*([\d,]+(?:\.\d{1,2})?)|([\d,]+(?:\.\d{1,2})?)\s*(?:rupees?|rupaye|\brs\b|\binr\b)",
                   re.IGNORECASE)


def amounts_in(text: str) -> list[Decimal]:
    values = []
    for match in MONEY.finditer(text):
        raw = (match.group(1) or match.group(2) or "").replace(",", "")
        if raw:
            values.append(Decimal(raw))
    return values
