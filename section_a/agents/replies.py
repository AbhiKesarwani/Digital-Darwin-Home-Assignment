"""Evidence-backed reply templates (English and Hinglish).

Used when the model's draft fails validation, when the budget is spent, and always
for identity problems and abstentions, where a free-form reply could leak data.
Every amount comes from the decision; nothing here promises a payment.
"""

from __future__ import annotations

from decimal import Decimal

from agents.evidence import Decision


def _hi(language: str) -> bool:
    return language == "hinglish"


def _inr(amount: Decimal) -> str:
    return f"₹{amount:,.2f}".replace(".00", "")


def ask_order(language: str) -> str:
    if _hi(language):
        return "Madad ke liye kya aap apna order ID aur account par darj naam ya customer ID bata sakte hain?"
    return "To help with this, could you share your order ID and the name or customer ID on your account?"


def ask_identity(language: str) -> str:
    if _hi(language):
        return ("Is order ki details aapke diye gaye naam se match nahi ho rahi hain. Kya aap sahi order ID aur "
                "account par darj naam ya customer ID confirm kar sakte hain?")
    return ("We could not match the details you gave to this order. Could you confirm the order ID and the name "
            "or customer ID on the account that placed it?")


def ask_which_order(language: str) -> str:
    if _hi(language):
        return "Kaunse order ki baat ho rahi hai? Kya aap order ID bata sakte hain, taaki hum sahi order check kar sakein?"
    return "Which order is this about? Could you share the order ID so we can check the right one?"


def ask_quantity(language: str, item_names: list[str]) -> str:
    items = ", ".join(n for n in item_names if n) or "the item"
    if _hi(language):
        return f"{items} ke kitne packet/unit kharab ya missing hain? Kya aap sahi sankhya bata sakte hain, taaki hum refund check kar sakein?"
    return f"How many units of {items} are affected? Could you tell us the number so we can check the refund?"


def reason_not_found(language: str) -> str:
    return ("diya gaya order hamare records me nahi mila" if _hi(language)
            else "we could not find that order in our records")


def reason_insufficient(language: str) -> str:
    return ("hamare paas pakka jawab dene ke liye poori jaankari nahi hai" if _hi(language)
            else "we do not have enough verified information to give a reliable answer")


def reason_data(language: str) -> str:
    return ("is order ke records me gadbad hai" if _hi(language)
            else "the records for this order are inconsistent")


def reason_no_article(language: str) -> str:
    return ("is sawaal ke liye hamare help articles me jawab nahi mila" if _hi(language)
            else "our help articles do not cover this question")


def abstain(language: str, reason: str) -> str:
    if _hi(language):
        return f"Maaf kijiye, hum abhi iska jawab nahi de sakte: {reason}. Hamari support team aapse sampark karegi."
    return f"Sorry, we cannot answer this reliably right now: {reason}. Our support team will follow up with you."


def decision(language: str, outcome: Decision, order_id: str, names: dict[str, str]) -> str:
    # The amount belongs to the refundable lines only; a claimed line outside its window is named separately.
    refundable = [l for l in outcome.lines if l.get("eligible")] or outcome.lines
    declined = [l for l in outcome.lines if not l.get("eligible")] if outcome.eligible else []
    items = ", ".join(names.get(line["sku"], line["sku"]) for line in refundable) or "your order"
    hi = _hi(language)
    base = _decision(language, outcome, order_id, items, hi)
    if declined:
        skipped = ", ".join(names.get(line["sku"], line["sku"]) for line in declined)
        base += (f" {skipped} refund window ke bahar hai, isliye refund nahi hoga." if hi
                 else f" {skipped} is outside the refund window and is not refunded.")
    return base


def _decision(language: str, outcome: Decision, order_id: str, items: str, hi: bool) -> str:
    if outcome.escalate:
        amount = f" The eligible amount is {_inr(outcome.amount)}." if outcome.amount is not None else ""
        if hi:
            amount = f" Eligible amount {_inr(outcome.amount)} hai." if outcome.amount is not None else ""
            return (f"Order {order_id} ({items}) ka claim hamari senior team ko review ke liye bheja gaya hai.{amount} "
                    "Review ke baad hum aapko final jawab denge.")
        return (f"Your claim for order {order_id} ({items}) has been sent to our senior team for review.{amount} "
                "We will confirm the outcome after the review.")
    if outcome.eligible and outcome.amount is not None:
        wallet = outcome.method == "instant_wallet"
        if hi:
            via = " Gold member hone ke naate yeh aapke Saathi wallet me turant aayega." if wallet else ""
            return f"Order {order_id} ({items}) ke liye {_inr(outcome.amount)} ka refund banta hai.{via} Asuvidha ke liye maafi."
        via = " As a Gold member, it will go to your Saathi wallet instantly." if wallet else ""
        return f"Order {order_id} ({items}) qualifies for a refund of {_inr(outcome.amount)}.{via} Sorry for the trouble."
    if hi:
        return (f"Maaf kijiye, order {order_id} ({items}) refund window (perishable 48 ghante, baaki 7 din) ke bahar hai, "
                "isliye refund nahi ho sakta.")
    return (f"Sorry, order {order_id} ({items}) is outside the refund window (48 hours for perishable items, "
            "7 days for others), so it cannot be refunded.")


def status(language: str, order_id: str, records: list[dict]) -> str:
    if not records:
        return (f"Order {order_id} par abhi koi refund darj nahi hai." if _hi(language)
                else f"There is no refund recorded on order {order_id} yet.")
    parts = ", ".join(f"{_inr(Decimal(r['amount_inr']))} on {r['created_at'][:10]}" for r in records)
    if _hi(language):
        return (f"Order {order_id} par refund darj hai: {parts}. Yeh record hai; paisa aapke account me kab "
                "pahunchega, yeh isse confirm nahi hota.")
    return (f"Order {order_id} has a recorded refund: {parts}. This is our record of it; it does not confirm "
            "when the money reaches you.")


def information(language: str, articles: list[tuple[str, str]]) -> str:
    listed = "; ".join(f"{a} ({t})" for a, t in articles)
    if _hi(language):
        return f"Is baare me jaankari hamare help article me hai: {listed}."
    return f"You can find the details in our help article: {listed}."
