"""Deterministic BM25 retrieval over a folder of help articles.

The index is built in memory from whatever `KB-*.md` files the configured
folder holds. Nothing is shipped or cached: no embeddings, no metadata, no
fixed article IDs. The article ID is the file name without `.md`.

Normalization is deliberately small. Query and article text go through the
same steps, so a phrase only needs to map to one canonical token on both sides.
Negations, numbers (48, 7, 30, 5000) and the distinct concepts damaged /
spoiled / missing / wrong / late are kept apart on purpose.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ARTICLE_GLOB = "KB-*.md"
MAX_TOP_K = 10
SNIPPET_CHARS = 240
BM25_K1 = 1.5
BM25_B = 0.75
# A result must score at least this fraction of the best result, so top-k is never
# padded with weak matches. There is deliberately no absolute floor: BM25 scores
# depend on corpus size and on how common a term is, so any fixed number would
# reject valid matches in small collections or for terms that appear everywhere.
RELATIVE_CUTOFF = 0.4


class DocsError(RuntimeError):
    """The configured article folder cannot be used."""


# --- normalization -----------------------------------------------------------

# Multi-word expressions first (applied on lower-cased text), longest first.
PHRASES: tuple[tuple[str, str], ...] = (
    (r"\bnahi?n?\s+(?:aaya|aya|mila|mili|aayi|aai)\b", " missing "),
    (r"\bnot\s+(?:received|delivered|arrived|there|included)\b", " missing "),
    (r"\bpaise\s+wapas\b|\bpaisa\s+wapas\b|\bmoney\s+back\b|\bpaise\s+return\b", " refund "),
    (r"\bsad\s+gay[ae]\b|\bsad\s+gayi\b|\bkharab\s+ho\s+gay[ae]\b", " spoiled "),
    (r"\bder\s+se\b", " late "),
    (r"\bkab\s+tak\b|\bkitne\s+din\b", " when "),
    (r"\bwallet\s+me\b|\bwallet\s+mein\b", " wallet "),
)

# Single-word variants and Hinglish -> canonical token. Lemma-level only.
CANONICAL: dict[str, str] = {}


def _register(canonical: str, *variants: str) -> None:
    for variant in variants:
        CANONICAL[variant] = canonical


_register("refund", "refunds", "refunded", "refunding", "refand", "rifund", "reimburse", "reimbursed", "reimbursement")
_register("damaged", "damage", "broken", "broke", "crushed", "cracked", "torn", "toota", "tuta", "tootaa",
          "tutta", "phata", "phati", "fata", "leak", "leaks", "leaked", "leaking", "leakage", "dented", "kharab",
          "kharaab", "kharb", "karab", "kharabi")
_register("spoiled", "spoil", "spoilt", "rotten", "rot", "sad", "sada", "sade", "sadi", "sour", "khatta", "khatti",
          "stale", "mouldy", "moldy", "gala", "gali", "smelly", "smell", "smelled", "smells", "bad")
_register("missing", "miss", "gayab", "gaib", "absent", "short", "chhoot", "chhut")
_register("wrong", "galat", "incorrect", "different", "alag", "ulta", "mismatch")
_register("late", "delay", "delayed", "delays", "deri", "der", "slow", "overdue", "lateness")
_register("deliver", "delivered", "delivery", "deliveries", "delivering", "pahunch", "pahuncha", "pahunchaya")
_register("order", "orders", "ordered", "ordering", "aarder", "oder")
_register("item", "items", "saaman", "saman", "samaan", "samaan", "saamaan", "product", "products", "cheez",
          "cheezein", "packet", "packets", "pack")
_register("perishable", "perishables", "fresh", "jaldi")
_register("hour", "hours", "hr", "hrs", "ghanta", "ghante", "ghanta", "ghanton")
_register("day", "days", "din", "dino", "dinon")
_register("week", "weeks", "hafta", "hafte", "haftey")
_register("month", "months", "mahina", "mahine")
_register("rupee", "rupees", "rs", "inr", "rupaye", "rupaya", "rupay", "₹")
_register("gold", "golden")
_register("member", "members", "membership", "memberships", "sadasya")
_register("wallet", "wallets")
_register("instant", "instantly", "turant", "turat", "foran", "immediately", "immediate")
_register("escalate", "escalated", "escalation", "escalations", "senior", "review", "reviewed", "reviews")
_register("coupon", "coupons", "discount", "discounts", "promo", "voucher", "vouchers", "offer")
_register("fee", "fees", "charge", "charges", "shulk")
_register("status", "track", "tracking", "update", "updates", "kahan", "kahaan")
_register("cancel", "cancelled", "canceled", "cancellation", "cancelling", "radd")
_register("expire", "expired", "expires", "expiry", "expiring", "khatam")
_register("valid", "validity", "validate")
_register("quantity", "qty", "quantities", "kitne", "kitna", "count")
_register("whole", "poora", "pura", "entire", "complete", "sab", "sabhi", "saara", "sara")
_register("partial", "partially", "kuch", "some", "only")
_register("window", "windows")
_register("wapas", "return", "returned", "returns", "returning", "lautana", "lauta")

STOPWORDS = frozenset("""
a an the and or of to in on at by for with from as is are was were be been being am do does did done has have had
i me my mine we our you your he she it its they them their this that these those there here which who whom what
when where why how can could should would will shall may might must please kindly pls plz hi hello hey thanks
thank thankyou regards dear sir madam team support saathi mart so if then than too very just also again any
under about into out up down off around through per via
hai hain hota hoti hote ho hua hui hue tha thi the thay raha rahi rahe karna karo karein karen kare kar kiya
ka ki ke ko se me mein par pe ne aur ya bhi to toh hi ye yeh wo woh is us un in ek mera meri mere mujhe hum humein
aap aapka aapki aapke apna apni apne kya kyun kyon kaise kaun koi kuchh abhi phir fir lekin magar isliye
""".split())

_NUMBER_COMMA = re.compile(r"(?<=\d),(?=\d{3}\b)")
_TOKEN = re.compile(r"[a-z0-9ऀ-ॿ₹]+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


def normalize(text: str) -> list[str]:
    """Lower-case, fold phrases and variants, drop stopwords. Order is preserved."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = _NUMBER_COMMA.sub("", text)  # 5,000 -> 5000
    for pattern, replacement in PHRASES:
        text = re.sub(pattern, replacement, text)
    tokens = []
    for raw in _TOKEN.findall(text):
        token = CANONICAL.get(raw, raw)
        if token in STOPWORDS:
            continue
        if token not in CANONICAL.values() and len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]  # plain plural folding for words outside the vocabulary
        tokens.append(token)
    return tokens


# --- articles and index --------------------------------------------------------

@dataclass(frozen=True)
class Article:
    article_id: str
    title: str
    text: str


@dataclass(frozen=True)
class SearchHit:
    article_id: str
    title: str
    score: float  # a ranking signal, not a probability
    snippet: str


@dataclass
class Index:
    directory: Path
    articles: dict[str, Article]
    skipped: list[str] = field(default_factory=list)
    _tokens: dict[str, Counter] = field(default_factory=dict, repr=False)
    _lengths: dict[str, int] = field(default_factory=dict, repr=False)
    _df: Counter = field(default_factory=Counter, repr=False)
    _avg_len: float = 0.0

    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:
        top_k = max(1, min(int(top_k), MAX_TOP_K))
        terms = list(dict.fromkeys(normalize(query)))  # unique, keep order
        if not terms:
            return []
        n = len(self.articles)
        scored: list[tuple[float, str]] = []
        for article_id, counts in self._tokens.items():
            length = self._lengths[article_id]
            score = 0.0
            for term in terms:
                tf = counts.get(term, 0)
                if not tf:
                    continue
                df = self._df[term]
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                norm = tf + BM25_K1 * (1 - BM25_B + BM25_B * length / self._avg_len)
                score += idf * tf * (BM25_K1 + 1) / norm
            if score > 0:
                scored.append((round(score, 6), article_id))
        # Deterministic: score descending, then article ID ascending.
        scored.sort(key=lambda s: (-s[0], s[1]))
        if not scored:
            return []
        cutoff = scored[0][0] * RELATIVE_CUTOFF
        hits = []
        for score, article_id in scored[:top_k]:
            if score < cutoff:
                break
            article = self.articles[article_id]
            hits.append(SearchHit(article_id, article.title, round(score, 4), _snippet(article.text, set(terms))))
        return hits

    def get(self, article_id: str) -> Article | None:
        return self.articles.get(article_id)


def _title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip().lstrip("#").strip()
        if stripped:
            return stripped[:120]
    return fallback


def _snippet(text: str, terms: set[str]) -> str:
    """The sentence sharing the most query terms with the query (first on ties)."""
    body = [s.strip() for s in _SENTENCE.split(text) if s.strip() and not s.lstrip().startswith("#")]
    if not body:
        return ""
    best = max(body, key=lambda s: len(terms & set(normalize(s))))  # max() keeps the first maximum
    best = re.sub(r"^[-*]\s+", "", best)
    return best if len(best) <= SNIPPET_CHARS else best[: SNIPPET_CHARS - 1].rstrip() + "…"


def load_articles(directory: Path) -> tuple[dict[str, Article], list[str]]:
    """Read every KB-*.md file. Unreadable or empty files are skipped and reported."""
    if not directory.exists():
        raise DocsError(f"DOCS_DIR does not exist: {directory}")
    if not directory.is_dir():
        raise DocsError(f"DOCS_DIR is not a directory: {directory}")
    try:
        files = sorted(p for p in directory.iterdir() if p.is_file() and re.fullmatch(r"KB-.+\.md", p.name, re.I))
    except OSError as exc:
        raise DocsError(f"DOCS_DIR is not readable: {directory} ({exc})") from exc

    articles: dict[str, Article] = {}
    skipped: list[str] = []
    for path in files:
        article_id = path.stem
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            skipped.append(f"{path.name}: {type(exc).__name__}")
            continue
        if not text.strip():
            skipped.append(f"{path.name}: empty")
            continue
        articles[article_id] = Article(article_id, _title(text, article_id), text)
    if not articles:
        raise DocsError(f"no readable {ARTICLE_GLOB} articles in {directory}")
    return articles, skipped


def build_index(directory: str | Path) -> Index:
    """Build a fresh index from `directory`. Raises DocsError if it cannot."""
    directory = Path(directory)
    articles, skipped = load_articles(directory)
    index = Index(directory.resolve(), articles, skipped)
    for article_id, article in articles.items():
        tokens = normalize(article.title + "\n" + article.text)
        index._tokens[article_id] = Counter(tokens)
        index._lengths[article_id] = max(len(tokens), 1)
        index._df.update(set(tokens))
    index._avg_len = sum(index._lengths.values()) / len(index._lengths)
    return index
