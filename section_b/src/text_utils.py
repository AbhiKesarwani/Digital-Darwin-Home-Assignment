"""Deterministic text helpers: word counting, normalization, entity grounding, amount parsing, shingling,
and a HEURISTIC Hinglish marker score. Pure stdlib."""
from __future__ import annotations

import re
import unicodedata

_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', " ": " "})
DEVANAGARI = re.compile(r"[ऀ-ॿ]")


def word_count(text: str) -> int:
    """Assignment length unit: whitespace-separated tokens (English and Romanized Hindi counted the same way)."""
    return len(text.split())


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).translate(_QUOTES)).strip()


def normalize_for_dup(text: str) -> str:
    """Lowercase, punctuation-free, whitespace-collapsed form used for exact-duplicate detection."""
    t = clean(text).lower()
    t = re.sub(r"[^\w\s₹]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def find_span(text: str, value: str) -> str | None:
    """Case-insensitive match of `value` in `text` with alphanumeric boundaries; returns the span AS WRITTEN."""
    t, v = clean(text), clean(value)
    if not v:
        return None
    pat = r"(?<![A-Za-z0-9])" + r"\s+".join(re.escape(p) for p in v.split(" ")) + r"(?![A-Za-z0-9])"
    m = re.search(pat, t, flags=re.IGNORECASE)
    return m.group(0) if m else None


_NUM = re.compile(r"\d+(?:,\d+)*(?:\.\d+)?")
_CUR_BEFORE = re.compile(r"(₹|\brs\.?|\binr|\brupees?|\brupaye)\s*$", re.IGNORECASE)
_CUR_AFTER = re.compile(r"^\s*(rs\b\.?|rupees?\b|rupaye\b|rupay\b|inr\b|/-)", re.IGNORECASE)
_MULT_AFTER = re.compile(r"^\s?(k|lakh|lakhs|lac)(?![A-Za-z0-9])", re.IGNORECASE)


def extract_numbers(text: str) -> list[dict]:
    """All numeric values written in the text (amounts, quantities, dates...) with currency context.

    Handles Indian/Western comma grouping (1,25,000 / 125,000), decimals, 'k' and 'lakh' multipliers,
    and currency marks (₹, Rs, Rs., INR, rupees, /-). Digits glued to letters (O7821, SM3920471, 2kg excluded
    unless a currency/multiplier) are treated as parts of identifiers or units and skipped.
    """
    t = clean(text)
    out = []
    for m in _NUM.finditer(t):
        s, e = m.start(), m.end()
        prev = t[max(0, s - 8):s]
        nxt = t[e:e + 10]
        before_char = t[s - 1] if s > 0 else " "
        after_char = t[e] if e < len(t) else " "
        cur_before = bool(_CUR_BEFORE.search(prev))
        mult = _MULT_AFTER.match(nxt)
        cur_after = bool(_CUR_AFTER.match(nxt))
        if before_char.isalnum() and not cur_before:
            continue  # inside an identifier like O7821
        if after_char.isalnum() and not (mult or cur_after or nxt[:2].lower() == "rs"):
            continue  # unit or identifier like 2kg, 12abc
        raw = m.group(0)
        # reject malformed comma groupings such as 12,34567 (not a number format)
        if "," in raw:
            head, *groups = raw.split(".")[0].split(",")
            if not all(len(g) in (2, 3) for g in groups) or groups[-1] and len(groups[-1]) != 3:
                continue
        val = float(raw.replace(",", ""))
        if mult:
            val *= 1000 if mult.group(1).lower() == "k" else 100000
        out.append({"value": val, "text": raw, "currency": cur_before or cur_after, "start": s})
    return out


def amount_grounded(text: str, amount: float | int) -> bool:
    return any(abs(n["value"] - float(amount)) < 1e-6 for n in extract_numbers(text))


def currency_amounts(text: str) -> list[float]:
    return [n["value"] for n in extract_numbers(text) if n["currency"]]


# HEURISTIC language markers: frequent Romanized-Hindi words that are not also common English words.
HINDI_MARKERS = frozenset("""
hai hain nahi nahin nhi nai mera meri mere mujhe maine humne hamara hamari aap aapka aapki aapke kya kyun kyu kab
kaise kahan ka ki ke ko se mein tha thi hua hui hue gaya gayi gaye kar karo karna karke kiya kiye diya diye liya
raha rahi rahe wala wali wale bhi aur abhi tak jaldi bhai bhaiya yaar ji accha acha theek thik sahi galat bahut
bohot bilkul paisa paise wapas saman samaan hoga hogi chahiye dena bata batao bataiye kuch koi sab yeh ye woh wo
isko usko iska uska agar lekin toh na hamesha phir fir dobara kal aaj din hafte mahine wala karwa karwao milega
mila mili nikla kharab tuta tooti toota pura poora sirf zyada jyada kam par pe bas
""".split())


def hindi_marker_stats(text: str) -> dict:
    toks = re.findall(r"[a-z]+", clean(text).lower())
    n = sum(1 for w in toks if w in HINDI_MARKERS)
    return {"tokens": len(toks), "markers": n, "ratio": round(n / len(toks), 4) if toks else 0.0}


def guess_language(text: str, min_markers: int = 3, min_ratio: float = 0.04, english_max: int = 1) -> str:
    """HEURISTIC only: 'hinglish' | 'english' | 'uncertain'. Used to flag records for review, never to label."""
    st = hindi_marker_stats(text)
    if st["markers"] >= min_markers and st["ratio"] >= min_ratio:
        return "hinglish"
    if st["markers"] <= english_max:
        return "english"
    return "uncertain"


def word_shingles(text: str, n: int = 3) -> set[tuple[str, ...]]:
    toks = normalize_for_dup(text).split()
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


LABEL_LEAK_PATTERNS = re.compile(
    r"\b(late_delivery|missing_item|damaged_item|wrong_item|refund_status|payment_issue|cancel_order|"
    r"intent|sentiment|order_id|product_name|amount_inr|scenario|scenario_id|ddb-[a-z-]+-\d+)\b",
    re.IGNORECASE)


def label_leaks(text: str) -> list[str]:
    return sorted({m.group(0).lower() for m in LABEL_LEAK_PATTERNS.finditer(text)})
