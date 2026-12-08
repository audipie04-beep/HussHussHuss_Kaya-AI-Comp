"""Bid Leveler (owner: Aditya).

Puts supplier bids for one item on the same scope so they can be compared fairly, tracks what
changed between revisions of a bid, and recommends a vendor.

Run:  python -m agents.bid_leveler.agent data/bids/case_01/input.json
Eval: python -m agents.bid_leveler.eval data/bids/case_01

Design: a fixed workflow, not a free-roaming agent (Anthropic, "Building effective agents"):
1. Extract: one model call per bid file, run in parallel. The model only reads and quotes.
            Code checks the answer against the bid at once; if a quote isn't in the bid or a
            number isn't in its own quote, the model gets one retry with the problems listed
            (the "evaluator-optimizer" pattern, with the document as the judge).
2. Check:   shared.proof.verify confirms every quote is in the bid, and code checks that each
            number appears in its own quote.
3. Level:   for every scope item a bid doesn't clearly include, code adds a real price when one
            exists: first the vendor's own price for it, then prices other vendors quoted for the
            same item. Only when no bid prices it does code fall back to a % of base price, and it
            labels every such amount as an estimate.
4. Compare: code diffs each vendor's revisions (price, scope, lead time, risky terms). When a
            revision is only an amendment letter, code first carries over everything it doesn't
            change from the revision before, citing the earlier document.
5. Decide:  code picks the lowest leveled price among bids that don't fail spec compliance. It
            decides on its own only if that bid stays cheapest with every estimate at zero and at
            double; otherwise a person decides, with break-even amounts and questions to send.
            A person also decides when bids differ on tax (never estimated), or when a bid's model
            number isn't in the datasheets its spec check used. And when the top bids are within 1%,
            only one bid can be ranked, the winner has no warranty, two files share a vendor and
            revision, or any bid's price can't be confirmed: missing, not in its quote, per unit
            ("per section", "per day"), or changed by a revision letter without a new total.
            A bid file that can't be read (missing file, failed model call) is flagged, not fatal.
6. Ask:     code lists what each bid leaves out, leaves unclear or doesn't price, and drafts an
            email asking the vendor, marking the questions that could change the recommendation.
The model never does arithmetic and never picks the winner, so every number can be traced.

Two kinds of finding have no quote: scope items a bid never mentions (you can't quote an
absence) and the final "recommendation", which code computes from the other findings.
"""

import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from shared.documents import Document, load
from shared.llm import LLMResult, ask
from shared.proof import _normalize, quote_found, verify
from shared.schemas import AgentOutput, Evidence, Finding, build_output

# Bids whose leveled prices are within this share of the leader's are too close to call on price:
# a person decides. ASSUMPTION: 1%, smaller than the doubt in any estimate we add.
TIE = 0.01
# A base price that changes by more than this between two revisions is checked by a person, in case
# the new total covers a different scope or was misread. ASSUMPTION: 10%.
PRICE_JUMP = 0.10

# What a complete switchgear bid should cover, and the fallback estimate (share of base price) for
# an item a bid doesn't clearly include when no bid gives a price for it. None = flagged, never priced.
# ASSUMPTION: rough rules of thumb, not yet sourced, so every estimate is tested at zero and double.
# Override per run with "allowance_rates".
SCOPE: dict[str, tuple[str, float | None]] = {
    "freight": ("delivery to the jobsite", 0.03),
    "offloading": ("offloading, rigging and setting in place", 0.015),
    "startup_testing": ("field startup and testing by the manufacturer", 0.04),
    "training": ("training for the owner's staff", 0.005),
    "spare_parts": ("spare parts or spare fuses", 0.01),
    "warranty": ("manufacturer's warranty", None),
    "taxes": ("sales and use tax", None),
}


# ---------- Input and output ----------

class BidFile(BaseModel):
    vendor_id: str  # e.g. "V-A"
    path: str
    revision: int = 0  # higher = newer; only each vendor's newest revision is ranked


SpecVerdict = Literal["passes", "fails", "needs_review"]


class Input(BaseModel):
    project_id: str = "alpha"
    item_id: str
    bids: list[BidFile] = Field(min_length=1)
    # Verdicts from the spec compliance agent, by vendor: {"V-A": "fails", "V-B": "passes"}.
    # Anything else ("failed", "Pass") is rejected, so a typo can't make a failing vendor look like it passed.
    spec_verdicts: dict[str, SpecVerdict] = {}
    # The spec compliance agent's questions for each vendor (its result.gaps[].question), added to the
    # email this agent drafts for that vendor, so each vendor gets one email.
    spec_questions: dict[str, list[str]] = {}
    # The datasheets the spec compliance agent checked for each vendor (its product_paths), so this
    # agent can confirm they describe the model the bid offers: {"V-A": ["data/datasheets/vendor_a.pdf"]}.
    spec_documents: dict[str, list[str]] = {}
    # Override the fallback estimates, e.g. {"freight": 0.05}
    allowance_rates: dict[str, float] = {}


class LeveledBid(BaseModel):
    vendor_id: str
    revision: int
    file: str
    base_price: float | None
    currency: str | None
    quoted_adders: dict[str, float]  # vendor's own price for an item its base price excludes
    estimates: dict[str, float]  # amount added for an item not clearly included that the vendor didn't price
    estimate_sources: dict[str, str]  # where each estimate comes from
    leveled_price: float | None  # base + quoted adders + estimates
    leveled_price_low: float | None  # same, with every estimate at zero
    leveled_price_high: float | None  # same, with every estimate doubled
    scope: dict[str, str]  # scope item -> included / excluded / not_mentioned / unclear
    lead_time_weeks_min: float | None
    lead_time_weeks_max: float | None
    validity_days: int | None
    risky_terms: list[str]  # e.g. ["escalation", "validity"]
    spec_verdict: SpecVerdict | None
    model_numbers: list[str] = []  # model numbers the bid names, each checked to be in the bid
    carried_over: list[str] = []  # facts taken from an earlier revision because this one only amends it
    # Why base_price can't be trusted as the bid's total, e.g. "the price is stated per section"; None if it
    # can. A bid with a price_issue that doesn't fail spec compliance always goes to a person.
    price_issue: str | None = None


class RevisionChange(BaseModel):
    vendor_id: str
    from_revision: int
    to_revision: int
    price_change: float | None
    leveled_price_change: float | None
    scope_changes: dict[str, str]  # e.g. {"startup_testing": "included -> excluded"}
    lead_time_max_change_weeks: float | None
    new_risky_terms: list[str]


class VendorQuestions(BaseModel):
    vendor_id: str
    affects_recommendation: bool  # True if the answers could change who wins
    questions: list[str]
    email: str  # draft for a person to review and send


class Result(BaseModel):
    bids: list[LeveledBid]  # newest revision per vendor, lowest leveled price first
    recommended_vendor_id: str | None
    reasons: list[str]
    revisions: list[RevisionChange]
    allowance_rates: dict[str, float]  # fallback estimates, used only where no bid gives a price
    questions: list[VendorQuestions]  # what to ask each vendor before deciding
    self_corrections: list[str]  # bids the model re-read after the checker found problems


# ---------- What the model returns for one bid ----------

ScopeName = Literal[tuple(SCOPE)]


class Quote(BaseModel):
    text: str = Field(description="Exact words from the bid, copied character for character, under 30 words")
    page: int = Field(description='Page number from the <page number="..."> tag')
    _doc: Document | None = None  # set by code when the quote is carried over from an earlier revision


class ScopeItem(BaseModel):
    scope: ScopeName
    status: Literal["included", "excluded", "not_mentioned", "unclear"]
    detail: str = Field(description="Short plain-English summary, e.g. 'FOB factory, buyer pays freight'")
    quote: Quote | None = Field(description="Required unless status is not_mentioned")
    price_if_added: float | None = Field(description="Only if the bid itself states a price for adding this "
                                         "item (an option or adder), as a plain number; otherwise null")
    price_quote: Quote | None = Field(description="The bid's words stating price_if_added; null if it is null")


class Term(BaseModel):
    kind: Literal["validity", "payment", "escalation", "warranty", "extra_charges", "other"]
    summary: str
    risky: bool = Field(description="True if this term shifts cost, risk or schedule onto the buyer")
    quote: Quote


class Extract(BaseModel):
    amends_previous: bool = Field(description="True only if this document amends an earlier bid and says the "
                                  "terms it doesn't mention stay the same")
    base_price: float | None = Field(description="Total price for the base scope as a plain number, e.g. 199900.00")
    currency: str | None = Field(description="ISO currency code, e.g. USD")
    price_quote: Quote | None
    lead_time_weeks_min: float | None
    lead_time_weeks_max: float | None
    lead_time_quote: Quote | None
    validity_days: int | None = Field(description="Number of days the price is valid")
    scope: list[ScopeItem] = Field(description="Exactly one entry for each scope item")
    terms: list[Term]
    model_numbers: list[str] = Field(default=[], description="The manufacturer's model or catalog numbers for "
                                     "the equipment offered, copied exactly from the bid; empty if it names none")


SCOPE_LIST = "\n".join(f"- {name}: {desc}" for name, (desc, _) in SCOPE.items())

SYSTEM = f"""You read one supplier bid for construction equipment and extract its commercial terms,
so it can be compared fairly with other bids. You only read and quote. Code does all arithmetic.

Report each of these scope items exactly once:
{SCOPE_LIST}

Scope status:
- included: the bid clearly says it is part of the price.
- excluded: the bid says it is not included, is "by others", or costs extra.
  "FOB factory" or "ex works" means freight is excluded.
- not_mentioned: the bid says nothing about it. Set quote to null.
- unclear: the bid mentions it, but you can't tell whether it is in the price, or the bid contradicts
  itself (for example, listed as included on one page and "quoted separately" on another). Quote one
  side and describe both in detail. General boilerplate such as "unless otherwise stated" gives way to
  a specific statement in the bid; that is not a contradiction.

Prices for items: if the bid offers an excluded or unclear item for an extra price (an option,
adder or "ADD" line for that same item), set price_if_added to that price and quote the words that
state it in price_quote. An option for something else, such as an extended warranty or a factory
witness test, is not a price for field startup or any other item. Never estimate price_if_added.

Terms: list every condition that affects cost, risk or schedule: price validity, payment terms,
price escalation or metals adjustment, warranty, extra charges (such as per-day rates), and anything
unusual. Set risky to true when it shifts cost, risk or schedule onto the buyer, for example price
validity under 30 days, escalation or metals adjustment, payment before delivery, or extra charges.
Firm prices and plain net 30 payment are not risky.

Numbers:
- base_price: the total price for the base scope as a plain number (199900.00, not "$199,900").
- Lead time "30 to 34 weeks" means min 30 and max 34. A single number sets both.
- If a value isn't in the bid, use null. Never guess or calculate.

Amendments: if this document only changes an earlier bid (for example a revision or clarification
letter saying other terms stay the same), set amends_previous to true and report only what this
document says. Mark everything else not_mentioned or null; code carries it over from the earlier bid.

Quotes: copy the bid's words character for character, under 30 words, with the page number from
the <page number="..."> tag. Quote the words that prove the status or value."""

STATUS = {"included": "complies", "excluded": "deviates", "not_mentioned": "missing", "unclear": "unclear"}
CONFIDENCE = {"included": 0.9, "excluded": 0.9, "not_mentioned": 0.75, "unclear": 0.5}


@dataclass
class _Read:  # one bid file after extraction
    file: BidFile
    doc: Document
    extract: Extract
    scope: dict[str, ScopeItem]
    leveled: LeveledBid | None = None
    carried: list[str] = field(default_factory=list)  # facts carried over from the previous revision
    error: str | None = None  # why the bid file couldn't be read; then nothing else about it is known
    # The amendment's own words changing the price ("Deduct $12,000.00 ...") when it gives no new total,
    # so the price carried over from the earlier revision is out of date.
    price_change_quote: Quote | None = None
    model_doc: Document | None = None  # where carried-over model numbers come from


RETRY = """Your previous answer is below, followed by problems a checker found by comparing it with
the document. Return the whole form again with these problems fixed. Copy every quote character for
character from the document above. If something really isn't in the bid, use null or not_mentioned
instead of guessing."""


def _num(number: float) -> str:
    return str(int(number)) if number == int(number) else str(number)


def _problems(doc: Document, ex: Extract) -> list[str]:
    """Check the model's answer against the bid itself, before anything else uses it."""
    problems = []

    def check(label: str, quote: Quote | None) -> None:
        if quote is not None and not any(quote_found(quote.text, page) for page in doc.pages):
            problems.append(f'{label}: the quote "{quote.text}" is not in the document')

    if ex.base_price is not None:
        check("price", ex.price_quote)
        if not _in_quote(ex.base_price, ex.price_quote, doc):
            problems.append(f"base_price {_num(ex.base_price)} is not in price_quote, or price_quote is not "
                            "copied exactly from the document")
    if ex.lead_time_weeks_max is not None:
        check("lead time", ex.lead_time_quote)
        numbers = [n for n in (ex.lead_time_weeks_min, ex.lead_time_weeks_max) if n is not None]
        if not all(_in_quote(n, ex.lead_time_quote, doc) for n in numbers):
            problems.append("the lead time numbers are not in lead_time_quote, or it is not copied exactly")
    reported = set()
    for item in ex.scope:
        reported.add(item.scope)
        if item.status != "not_mentioned" and item.quote is None:
            problems.append(f"{item.scope}: status {item.status} needs a quote")
        check(item.scope, item.quote)
        if item.price_if_added is not None:
            check(f"{item.scope} price", item.price_quote)
            if not _in_quote(item.price_if_added, item.price_quote, doc):
                problems.append(f"{item.scope}: price_if_added {_num(item.price_if_added)} is not in "
                                "price_quote, or price_quote is not copied exactly")
    problems += [f"{name}: not reported; report every scope item" for name in SCOPE if name not in reported]
    for term in ex.terms:
        check(term.kind, term.quote)
    for model in ex.model_numbers:
        if not _model_in(model, doc):
            problems.append(f'model number "{model}" is not in the document; copy it exactly or leave it out')
    if ex.validity_days is not None and not _validity_in(ex.validity_days, ex, doc):
        problems.append(f"validity_days {ex.validity_days} is not stated as a number of days in the bid; "
                        "use null if the bid doesn't give one")
    if _currency(ex.currency) and not _currency_in(_currency(ex.currency), doc):
        problems.append(f"currency {ex.currency} is not stated in the bid; use null if the bid doesn't say")
    return problems


def _extract(doc: Document, item_id: str) -> tuple[Extract, list[LLMResult], str | None]:
    """Read one bid. Returns the answer, every model call made, and a note if it needed a retry."""
    # Document first, request last: models answer long-document questions better this way.
    prompt = f"{doc.to_prompt()}\n\nExtract the commercial terms of this bid for item {item_id}."
    first = ask(SYSTEM, prompt, Extract)
    problems = _problems(doc, first.parsed)
    if not problems:
        return first.parsed, [first], None
    listed = "\n".join(f"- {p}" for p in problems)
    try:
        retry = ask(SYSTEM, f"{prompt}\n\n{RETRY}\n\n<previous_answer>\n{first.parsed.model_dump_json()}\n"
                            f"</previous_answer>\n\n<problems>\n{listed}\n</problems>", Extract)
    except Exception as error:  # e.g. a rate limit: keep the first answer; the checks below still apply to it
        return first.parsed, [first], (f"{doc.path.name}: the retry failed ({str(error)[:200]}); kept the first "
                                       f"answer, which has {len(problems)} problems")
    left = _problems(doc, retry.parsed)
    best = retry.parsed if len(left) < len(problems) else first.parsed
    note = f"{doc.path.name}: retried once; {len(problems) - min(len(left), len(problems))} of {len(problems)} problems fixed"
    return best, [first, retry], note


UNREPORTED = "The model did not report this item"


def _scope_by_name(extract: Extract) -> dict[str, ScopeItem]:
    """One entry per scope item. Items the model skipped or didn't quote become 'unclear'."""
    items: dict[str, ScopeItem] = {}
    for item in extract.scope:
        if item.scope in items:
            continue
        if item.status != "not_mentioned" and item.quote is None:
            item.status, item.detail = "unclear", f"{item.detail} (no quote given)"
        items[item.scope] = item
    return {name: items.get(name) or ScopeItem(scope=name, status="unclear", quote=None, price_if_added=None,
                                               price_quote=None, detail=UNREPORTED)
            for name in SCOPE}


def _unread() -> Extract:
    """Stands in for a bid that couldn't be read: nothing known, so nothing is claimed about it."""
    return Extract(amends_previous=False, base_price=None, currency=None, price_quote=None,
                   lead_time_weeks_min=None, lead_time_weeks_max=None, lead_time_quote=None, validity_days=None,
                   scope=[], terms=[], model_numbers=[])


def _carry_over(old: _Read, new: _Read) -> None:
    """Fill in what an amendment letter doesn't change from the revision before it."""
    ex, prev = new.extract, old.extract

    def keep(quote: Quote | None) -> Quote | None:  # same quote, still pointing at the earlier document
        if quote is None:
            return None
        copy = quote.model_copy()
        copy._doc = quote._doc or old.doc
        return copy

    if ex.base_price is None and prev.base_price is not None:
        ex.base_price, ex.currency, ex.price_quote = prev.base_price, prev.currency, keep(prev.price_quote)
        new.carried.append("price")
        # A letter that changes the price without a new total ("Deduct $12,000.00 from the base price")
        # makes the carried price out of date. Code never does that arithmetic: a person checks it.
        new.price_change_quote = _price_change(new)
    if ex.lead_time_weeks_max is None and prev.lead_time_weeks_max is not None:
        ex.lead_time_weeks_min, ex.lead_time_weeks_max = prev.lead_time_weeks_min, prev.lead_time_weeks_max
        ex.lead_time_quote = keep(prev.lead_time_quote)
        new.carried.append("lead_time")
    if ex.validity_days is None and prev.validity_days is not None:
        ex.validity_days = prev.validity_days
        new.carried.append("validity")
    if not ex.model_numbers and prev.model_numbers:
        ex.model_numbers, new.model_doc = list(prev.model_numbers), old.model_doc or old.doc
        new.carried.append("model_numbers")
    for name, item in new.scope.items():
        before = old.scope[name]
        # An item the model left out of its answer about a letter is one the letter doesn't change.
        if (item.status == "not_mentioned" or item.detail == UNREPORTED) and before.status != "not_mentioned":
            new.scope[name] = before.model_copy(update={"quote": keep(before.quote),
                                                        "price_quote": keep(before.price_quote)})
            new.carried.append(name)
    kinds = {t.kind for t in ex.terms}
    for term in prev.terms:
        if term.kind not in kinds:
            ex.terms.append(term.model_copy(update={"quote": keep(term.quote)}))
            if term.kind not in new.carried:
                new.carried.append(term.kind)


def _money(currency: str | None, amount: float) -> str:
    return f"{currency or ''} {amount:,.2f}".strip()


def _flat(text: str) -> str:
    """Lower case, no commas or table separators, single spaces, curly quotes and dashes made plain
    (as the quote checker does): '$193,500.00 |' -> '$193500.00'."""
    return " ".join(_normalize(text).replace(",", "").replace("|", " ").split())


def _numbers(text: str) -> list[float]:
    """Every whole number in the text: '$1,935,000.00, 30-34 weeks' -> [1935000.0, 30.0, 34.0]."""
    return [float(n) for n in re.findall(r"\d+(?:\.\d+)?", _flat(text))]


def _in_quote(number: float | None, quote: Quote | None, doc: Document) -> bool:
    """True if the number is one of the numbers in its quote (193500 in '$193,500.00', but not in
    '$1,935,000.00') and the quote is copied exactly from the bid. The quote checker allows tiny
    wording differences; numbers get none."""
    if number is None or quote is None:
        return False
    source = quote._doc or doc  # a carried-over quote comes from the earlier revision
    words = _flat(quote.text)
    return (any(abs(n - number) < 0.005 for n in _numbers(quote.text))
            and any(words in _flat(page) for page in source.pages))


def _context(quote: Quote | None, doc: Document) -> str:
    """The whole lines of the bid a quote was copied from (flattened), so the words around it count:
    '$52,000.00' on the line '$52,000.00 per section, four (4) sections' is a price per section.
    Empty if the quote isn't copied exactly from the bid."""
    if quote is None:
        return ""
    target = _flat(quote.text)
    for page in (quote._doc or doc).pages:
        lines = [flat for flat in (_flat(line) for line in page.splitlines()) if flat]
        start = " ".join(lines).find(target)
        if start < 0 or not target:
            continue
        end, position, kept = start + len(target), 0, []
        for line in lines:
            if position < end and position + len(line) > start:
                kept.append(line)
            position += len(line) + 1
        return " ".join(kept)
    return ""  # not copied exactly from the bid: no context to trust


# A price for one unit, day or hour rather than for the whole scope. "per specification section 26 24 13"
# is a reference, not a unit, hence no number right after the unit word.
_PER_UNIT = re.compile(
    r"(?:\bper\b|/)\s*(?:unit|section|vertical section|cubicle|panel|breaker|piece|pc|module|lineup|item|"
    r"day|diem|hour|hr|week|wk|month|visit|trip|technician|man-?day|each|ea)\b(?!\s*\d)"
    r"|\d\s*(?:each|ea)\b|\bunit (?:price|cost|rate)\b|\bprice,? each\b|\beach price\b|@\s*[$€£]?\s*\d")
_TOTAL = re.compile(r"\b(?:total|lump sum)\b")
# Words that change a price rather than state one: "Deduct $12,000.00", "credit of", "less 5%".
_CHANGE = re.compile(r"\b(?:deduct\w*|credit\w*|add|adds|added|addition\w*|increas\w*|decreas\w*|reduc\w*|"
                     r"discount\w*|less|lower\w*|rais\w*|adjust\w*)\b")
# The narrower set for a quote given as the base price: "Deduct $12,000.00 from the base price" is not a total.
_STATES_CHANGE = re.compile(r"\b(?:deduct\w*|credit\w*|discount\w*|reduc\w*|increas\w*|decreas\w*|less)\b")
_MONEY = re.compile(r"[$€£₹]\s?\d|\d\s?(?:usd|eur|gbp|cad|aud|dollars)\b|\b(?:usd|eur|gbp|cad|aud)\s?\d")


def _basis_issue(number: float, quote: Quote | None, doc: Document) -> str | None:
    """Why a price may be for one unit (section, day, ...) rather than the whole lot; None if it isn't."""
    context = _context(quote, doc)
    if not _PER_UNIT.search(context):
        return None
    # "Unit price $98,400.00; total $196,800.00": the number right after "total" is the lot price.
    for match in re.finditer(r"\d+(?:\.\d+)?", context):
        if abs(float(match.group()) - number) < 0.005 and _TOTAL.search(context[max(0, match.start() - 40):match.start()]):
            return None
    return f'it may be a price per unit, not for the whole scope: "{context[:160]}"'


def _price_change(read: _Read) -> Quote | None:
    """A line of an amendment that changes the price without stating a new total, unless it is a
    price the model recorded for a scope item."""
    priced = {_flat(item.price_quote.text) for item in read.scope.values() if item.price_quote}
    for number, page in enumerate(read.doc.pages, start=1):
        for line in page.splitlines():
            flat = _flat(line)
            if not _CHANGE.search(flat) or any(p and p in flat for p in priced):
                continue
            if _MONEY.search(flat) or (re.search(r"\d\s?%", flat) and re.search(r"\b(?:price|bid|total)", flat)):
                return Quote(text=" ".join(line.split()), page=number)
    return None


def _lead_unit_issue(ex: Extract, doc: Document) -> str | None:
    """Why the lead time numbers may not be weeks: the bid gives them in months or days."""
    context = _context(ex.lead_time_quote, doc)
    if ex.lead_time_weeks_max is None or re.search(r"\b(?:weeks?|wks?)\b", context):
        return None
    if re.search(r"\b(?:months?|mos?|days?)\b", context):
        return f'the bid gives the lead time in months or days, not weeks: "{context[:160]}"'
    return None


def _validity_in(days: int, ex: Extract, docs: Document | list[Document]) -> bool:
    """True if the bid says its price holds for this many days: the number of days on a line about
    validity ('valid for 15 days', 'Prices firm for 20 days', 'expires 60 days from issue')."""
    docs = docs if isinstance(docs, list) else [docs]
    lines = [_context(t.quote, docs[0]) for t in ex.terms]
    lines += [_flat(line) for doc in docs for page in doc.pages for line in page.splitlines()]
    return any(re.search(r"\b(?:valid\w*|firm|expir\w*|good for|accept\w*)\b", line) and re.search(r"\bdays?\b", line)
               and any(n == days for n in _numbers(line)) for line in lines)


# How a bid names a currency. "CAD drawings" is not Canadian dollars, so CAD needs a number or "$" next to it.
_CURRENCY_WORDS = {
    "USD": r"\busd\b|\bus\$|\bu\.?s\.? dollars?\b|\bunited states dollars?\b",
    "EUR": r"\beur\b|€|\beuros?\b",
    "GBP": r"\bgbp\b|£|\bpounds? sterling\b",
    "CAD": r"\bcad\s?[$\d]|\d\s?cad\b|\bc\$|\bcanadian dollars?\b",
    "AUD": r"\baud\b|\ba\$|\baustralian dollars?\b",
    "INR": r"\binr\b|₹|\brupees?\b",
}
_SYMBOLS = {"$": {"USD", "CAD", "AUD", "NZD", "SGD", "HKD", "MXN"}, "€": {"EUR"}, "£": {"GBP"}, "₹": {"INR"}}


def _currency_in(code: str, doc: Document) -> bool:
    """True if the bid states this currency: by code or name ('USD', 'US dollars'), or, when it names
    no currency at all, by a symbol that fits it ('$' fits USD, not EUR)."""
    text = _flat(" ".join(doc.pages))
    if code not in _CURRENCY_WORDS:
        return bool(re.search(rf"\b{code.lower()}\b", text))
    named = {c for c, words in _CURRENCY_WORDS.items() if re.search(words, text)}
    if named:
        return code in named
    return any(symbol in text and code in fits for symbol, fits in _SYMBOLS.items())


def _alnum(text: str) -> str:
    """Letters and digits only, lower case: 'APX-LV2000 / 480' -> 'apxlv2000480'."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _model_in(model: str, doc: Document) -> bool:
    """True if a model number is long enough to mean something and the bid really names it."""
    return len(_alnum(model)) >= 4 and any(_flat(model) in _flat(page) for page in doc.pages)


def _names_model(model: str, text: str) -> bool:
    """True if the text names the model: its letters and digits in order, at most two other characters
    between them, starting at a word boundary and not running on into more digits. So 'APX-LV2000-480'
    matches 'APX LV2000 480', but 'AX-4000' doesn't match 'max 4000A' and 'AX-400' doesn't match 'AX-4000'."""
    chars = _alnum(model)
    pattern = r"(?<![a-z0-9])" + r"[^a-z0-9]{0,2}".join(map(re.escape, chars)) + r"(?![0-9])"
    return bool(chars) and re.search(pattern, text.lower()) is not None


def _product_mismatch(vendor: str, models: list[str], datasheets: list[str]) -> str | None:
    """Why the datasheets the spec check used may describe a different product than the bid offers."""
    try:
        text = " ".join(page for path in datasheets for page in load(path).pages)
    except Exception as error:  # a missing or unreadable datasheet: say so, don't stop the run
        return f"{vendor}'s datasheets couldn't be opened ({type(error).__name__}: {str(error)[:120]}), so we couldn't confirm its spec check is about the product bid"
    if any(_names_model(m, text) for m in models):
        return None
    return (f"{vendor}'s bid offers {', '.join(models)}, which doesn't appear in the datasheets its spec check used "
            f"({', '.join(Path(p).name for p in datasheets)}), so that spec result may be about a different product")


def _own_price(item: ScopeItem, doc: Document) -> float | None:
    """The vendor's own price for adding an item, if the number really is in its quote and the bid,
    and it is a price for the item, not a rate per day or unit ('$1,800 per day')."""
    price = item.price_if_added
    if price is None or not _in_quote(price, item.price_quote, doc) or _basis_issue(price, item.price_quote, doc):
        return None
    return price


def _quoted_adders(scope: dict[str, ScopeItem], rates: dict[str, float | None], doc: Document) -> dict[str, float]:
    """Items a bid excludes but prices itself, e.g. 'startup offered as an adder of $6,800'."""
    return {name: price for name, item in scope.items()
            if item.status == "excluded" and rates[name] is not None and (price := _own_price(item, doc)) is not None}


def _estimate(name: str, item: ScopeItem, base: float, rate: float, currency: str | None,
              references: dict[str, dict[str, float]], doc: Document) -> tuple[float, str] | None:
    """An amount for an item the bid doesn't clearly include and doesn't price, and where it came from.

    Real prices first: the vendor's own price (when the bid is unclear about the item), then what
    other vendors quoted for the same item. Only if no bid prices it, a share of the base price."""
    if (own := _own_price(item, doc)) is not None:
        return own, "this vendor's own price for it; the bid is unclear whether it is already included"
    quoted = {vendor: adders[name] for vendor, adders in references.items() if name in adders}
    if quoted:
        listed = " and ".join(f"{vendor} ({_money(currency, price)})" for vendor, price in quoted.items())
        return round(sum(quoted.values()) / len(quoted), 2), f"price quoted for the same item by {listed}"
    if rate:
        return round(base * rate, 2), f"rule of thumb: {rate:.1%} of base price; no bid prices it"
    return None


def _currency(code: str | None) -> str | None:
    """An ISO code such as USD, or None. A bare "$" could be US, Canadian or Australian dollars."""
    code = (code or "").strip().upper()
    return code if re.fullmatch(r"[A-Z]{3}", code) else None


def _level(bid_file: BidFile, doc: Document, extract: Extract, scope: dict[str, ScopeItem],
           rates: dict[str, float | None], references: dict[str, dict[str, float]],
           spec_verdict: SpecVerdict | None, carried: list[str], docs: list[Document] | None = None,
           model_doc: Document | None = None) -> LeveledBid:
    """references: other vendors' own prices for items, {vendor: {item: price}}, in this bid's currency.
    docs: this revision and the earlier ones, for facts carried over from them."""
    base = extract.base_price
    docs = docs or [doc]
    adders, estimates, sources = {}, {}, {}
    if base is not None:
        adders = _quoted_adders(scope, rates, doc)
        for name, item in scope.items():
            if item.status == "included" or name in adders or rates[name] is None:
                continue
            if found := _estimate(name, item, base, rates[name], extract.currency, references, doc):
                estimates[name], sources[name] = found
    total = lambda share: round(base + sum(adders.values()) + share * sum(estimates.values()), 2)  # noqa: E731
    return LeveledBid(
        vendor_id=bid_file.vendor_id, revision=bid_file.revision, file=doc.path.name,
        base_price=base, currency=_checked_currency(extract, doc),
        quoted_adders=adders, estimates=estimates, estimate_sources=sources,
        leveled_price=total(1) if base is not None else None,
        leveled_price_low=total(0) if base is not None else None,
        leveled_price_high=total(2) if base is not None else None,
        scope={name: item.status for name, item in scope.items()},
        # Weeks only: a lead time the bid gives in months or days is left out (and flagged), not converted.
        lead_time_weeks_min=None if _lead_unit_issue(extract, doc) else extract.lead_time_weeks_min,
        lead_time_weeks_max=None if _lead_unit_issue(extract, doc) else extract.lead_time_weeks_max,
        validity_days=extract.validity_days if extract.validity_days is not None and _validity_in(
            extract.validity_days, extract, docs if "validity" in carried else [doc]) else None,
        risky_terms=sorted({t.kind for t in extract.terms if t.risky}),
        spec_verdict=spec_verdict, carried_over=carried,
        model_numbers=[m for m in extract.model_numbers if _model_in(m, model_doc or doc)],
    )


def _checked_currency(extract: Extract, doc: Document) -> str | None:
    """The model's currency code, if the document the price came from states it; otherwise None."""
    code = _currency(extract.currency)
    source = (extract.price_quote and extract.price_quote._doc) or doc
    return code if code and _currency_in(code, source) else None


def _evidence(doc: Document, quote: Quote | None) -> list[Evidence]:
    if quote is None:
        return []
    doc = quote._doc or doc  # a carried-over quote cites the earlier revision it came from
    return [Evidence(doc_id=doc.doc_id, file=doc.path.name, page=quote.page, quote=quote.text)]


def _finding(vendor: str, topic: str, status: str, explanation: str, confidence: float,
             evidence: list[Evidence], found: str | None = None, expected: str | None = None,
             needs_human: bool = False) -> Finding:
    return Finding(finding_id="", topic=f"{vendor}/{topic}", status=status, expected=expected, found=found,
                   explanation=explanation, confidence=confidence, needs_human=needs_human, evidence=evidence)


def _price_issue(read: _Read, previous: _Read | None) -> str | None:
    """Why this bid's base price can't be used as its total; None if it can."""
    ex, doc = read.extract, read.doc
    if read.error:
        return f"the bid file couldn't be read ({read.error})"
    if ex.base_price is None:
        return "no base price found"
    if read.price_change_quote:
        return (f'revision {read.file.revision} changes the price ("{read.price_change_quote.text}") without '
                "stating a new total, so the price shown is the earlier revision's")
    if not _in_quote(ex.base_price, ex.price_quote, doc):
        return f"{_money(None, ex.base_price)} isn't one of the numbers in its quote, or the quote isn't in the bid"
    if _STATES_CHANGE.search(_flat(ex.price_quote.text)):
        return f'its quote states a change to a price, not a total: "{ex.price_quote.text}"'
    if basis := _basis_issue(ex.base_price, ex.price_quote, doc):
        return basis
    same = previous is None or previous.error or previous.file.revision == read.file.revision
    before = None if same else previous.extract.base_price
    if before and abs(ex.base_price - before) > PRICE_JUMP * before:
        return (f"it changed {(ex.base_price - before) / before:+.0%} from revision {previous.file.revision} "
                f"({_money(None, before)}); confirm the new total covers the same scope")
    return None


def _findings(read: _Read) -> list[Finding]:
    """Findings for a vendor's newest revision: price, lead time, each scope item, each term."""
    vendor, doc, ex, bid = read.file.vendor_id, read.doc, read.extract, read.leveled
    if read.error:  # nothing in the file is known, so nothing is claimed about it
        return [_finding(vendor, "bid_file", "missing", f"Couldn't read {doc.path.name}: {read.error}. This bid "
                         "isn't ranked; check the file and run again.", 0.3, [], needs_human=True)]
    money = lambda amount: _money(bid.currency, amount)  # noqa: E731
    out = []

    if ex.base_price is None:
        out.append(_finding(vendor, "price", "missing", "No base price found, so this bid can't be ranked.",
                            0.75, [], needs_human=True))
    elif bid.price_issue:
        out.append(_finding(vendor, "price", "unclear", f"Base price {money(ex.base_price)} can't be used as this "
                            f"bid's total: {bid.price_issue}. A person must confirm the total.", 0.3,
                            _evidence(doc, ex.price_quote) + _evidence(doc, read.price_change_quote),
                            found=money(ex.base_price), needs_human=True))
    else:
        out.append(_finding(vendor, "price", "complies", f"Base price {money(ex.base_price)}.", 0.9,
                            _evidence(doc, ex.price_quote), found=money(ex.base_price)))
    if _currency(ex.currency) and not bid.currency:
        out.append(_finding(vendor, "currency", "unclear", f"The model read the currency as {_currency(ex.currency)}, "
                            "but the bid doesn't state it; check it before comparing prices.", 0.3, [],
                            needs_human=True))

    low, high = ex.lead_time_weeks_min, ex.lead_time_weeks_max
    if high is None:
        out.append(_finding(vendor, "lead_time", "missing", "No lead time found; ask the vendor.", 0.75, []))
    elif unit := _lead_unit_issue(ex, doc):
        out.append(_finding(vendor, "lead_time", "unclear", f"Lead time not used: {unit}. Ask the vendor for "
                            "weeks.", 0.3, _evidence(doc, ex.lead_time_quote), needs_human=True))
    else:
        weeks = f"{low:g} to {high:g} weeks" if low is not None and low != high else f"{high:g} weeks"
        ok = _in_quote(high, ex.lead_time_quote, doc) and (low is None or _in_quote(low, ex.lead_time_quote, doc))
        out.append(_finding(vendor, "lead_time", "complies" if ok else "unclear",
                            f"Lead time {weeks}." if ok else f"Lead time {weeks} doesn't match its quote.",
                            0.9 if ok else 0.3, _evidence(doc, ex.lead_time_quote), found=weeks))
    if ex.validity_days is not None and bid.validity_days is None:
        out.append(_finding(vendor, "validity_days", "unclear", f"The model read the price validity as "
                            f"{ex.validity_days} days, but no line of the bid about validity says so; check it.",
                            0.3, [], needs_human=True))

    for name, item in read.scope.items():
        desc, evidence = SCOPE[name][0], _evidence(doc, item.quote)
        if item.status == "included":
            note = "Included in the price."
        elif name in bid.quoted_adders:
            note = f"Not in the base price; the bid prices it at {money(bid.quoted_adders[name])}, which is added."
        elif name in bid.estimates:
            note = (f"Not clearly included and this bid gives no price; estimated at "
                    f"{money(bid.estimates[name])} ({bid.estimate_sources[name]}). Tested at zero and double.")
        else:
            note = "Not clearly included; not priced, check it separately."
        rate = (item.price_if_added is not None and _in_quote(item.price_if_added, item.price_quote, doc)
                and _basis_issue(item.price_if_added, item.price_quote, doc))
        if rate:  # "$1,800 per day": a rate, not the item's price
            note += f" The bid's own price for it isn't used: {rate}."
        if (_own_price(item, doc) is not None or rate) and item.price_quote and item.price_quote.text != (item.quote and item.quote.text):
            evidence += _evidence(doc, item.price_quote)
        if item.status == "not_mentioned":
            note += " Ask the vendor to confirm."
        out.append(_finding(vendor, name, STATUS[item.status], note, 0.5 if rate else CONFIDENCE[item.status],
                            evidence, found=item.detail, expected=f"{desc} included", needs_human=bool(rate)))

    for term in ex.terms:
        note = term.summary + (" This shifts cost or risk to the buyer." if term.risky else "")
        out.append(_finding(vendor, term.kind, "deviates" if term.risky else "complies", note, 0.9,
                            _evidence(doc, term.quote), found=term.summary))
    for finding in out:
        if finding.topic.split("/", 1)[1] in read.carried:
            finding.explanation = (finding.explanation.rstrip(". ") + ". Carried over from the previous "
                                   "revision, which this one only amends.")
    return out


def _compare(old: _Read, new: _Read) -> tuple[RevisionChange, Finding | None]:
    """What changed between two revisions of one vendor's bid."""
    a, b = old.leveled, new.leveled
    diff = lambda x, y: round(y - x, 2) if x is not None and y is not None else None  # noqa: E731
    change = RevisionChange(
        vendor_id=b.vendor_id, from_revision=a.revision, to_revision=b.revision,
        price_change=diff(a.base_price, b.base_price),
        leveled_price_change=diff(a.leveled_price, b.leveled_price),
        scope_changes={n: f"{a.scope[n]} -> {b.scope[n]}" for n in SCOPE if a.scope[n] != b.scope[n]},
        lead_time_max_change_weeks=diff(a.lead_time_weeks_max, b.lead_time_weeks_max),
        new_risky_terms=[k for k in b.risky_terms if k not in a.risky_terms],
    )

    parts, evidence = [], []
    if change.price_change:
        parts.append(f"base price {change.price_change:+,.2f}")
        evidence += _evidence(old.doc, old.extract.price_quote) + _evidence(new.doc, new.extract.price_quote)
    for name, text in change.scope_changes.items():
        parts.append(f"{name} {text}")
        evidence += _evidence(old.doc, old.scope[name].quote) + _evidence(new.doc, new.scope[name].quote)
    if change.lead_time_max_change_weeks:
        parts.append(f"max lead time {change.lead_time_max_change_weeks:+g} weeks")
        evidence += _evidence(old.doc, old.extract.lead_time_quote) + _evidence(new.doc, new.extract.lead_time_quote)
    for kind in change.new_risky_terms:
        parts.append(f"new risky term: {kind}")
        evidence += [e for t in new.extract.terms if t.kind == kind and t.risky for e in _evidence(new.doc, t.quote)]
    if not parts:
        return change, None
    if change.leveled_price_change is not None:
        parts.append(f"leveled price {change.leveled_price_change:+,.2f}")
    worse = ((change.leveled_price_change or 0) > 0 or (change.lead_time_max_change_weeks or 0) > 0
             or bool(change.new_risky_terms))
    explanation = f"Revision {a.revision} -> {b.revision}: " + "; ".join(parts) + "."
    if new.carried:
        explanation += f" Revision {b.revision} only amends revision {a.revision}; unchanged terms carried over."
    if worse and (change.price_change or 0) < 0 and (change.leveled_price_change or 0) > 0:
        explanation += " The headline price went down, but the bid got more expensive once leveled."
    finding = _finding(b.vendor_id, "revision", "deviates" if worse else "complies", explanation, 0.9, evidence)
    return change, finding


def _recommend(bids: list[LeveledBid]) -> tuple[str | None, list[str], list[str], list[str]]:
    """Lowest leveled price among bids that can be ranked.

    Returns (winner, reasons, problems a person must resolve, vendors that could still win once
    the items nobody priced are priced)."""
    reasons, problems, rivals = [], [], []
    failed = [b.vendor_id for b in bids if b.spec_verdict == "fails"]
    unpriced = [b.vendor_id for b in bids if b.leveled_price is None]
    ranked = sorted((b for b in bids if b.leveled_price is not None and b.spec_verdict != "fails"),
                    key=lambda b: b.leveled_price)
    if failed:
        reasons.append(f"Left out for failing spec compliance: {', '.join(failed)}.")
    if unpriced:
        reasons.append(f"Left out because no price was found: {', '.join(unpriced)}.")
    # A bid whose price is missing or can't be confirmed might be the cheapest: a person checks it first.
    doubtful = [b for b in bids if b.spec_verdict != "fails" and b.price_issue]
    if doubtful:
        problems.append("The price of " + "; ".join(f"{b.vendor_id} can't be confirmed: {b.price_issue}"
                                                    for b in doubtful)
                        + ". The ranking may change once it is; check it before deciding")
    if not ranked:
        return None, reasons, ["No bid can be ranked", *problems], [b.vendor_id for b in doubtful]
    stated = {b.currency for b in ranked if b.currency}
    if len(stated) > 1:
        return None, reasons, ["Bids are in different currencies; convert them before comparing"], rivals
    unstated = [b.vendor_id for b in ranked if not b.currency]
    if unstated and stated:
        problems.append(f"{', '.join(unstated)} doesn't state a currency; compared as if it were {stated.pop()}")

    win = ranked[0]
    money = lambda amount: _money(win.currency, amount)  # noqa: E731
    names = lambda items: ", ".join(items)  # noqa: E731
    known = lambda b: b.leveled_price_low  # noqa: E731  (base + the vendor's own prices: all it actually quoted)
    parts = [f"base {money(win.base_price)}"]
    if win.quoted_adders:
        parts.append(f"its own prices for {names(win.quoted_adders)}")
    if win.estimates:
        parts.append(f"estimates for {names(win.estimates)}")
    reasons.insert(0, f"{win.vendor_id} has the lowest leveled price: {money(win.leveled_price)} "
                      f"({' plus '.join(parts)}).")
    cheapest = min(ranked, key=lambda b: b.base_price)
    if cheapest is not win:
        missing = names([*cheapest.quoted_adders, *cheapest.estimates])
        reasons.append(f"{cheapest.vendor_id} is cheapest on paper ({money(cheapest.base_price)}) but doesn't "
                       f"include {missing}; leveled {money(cheapest.leveled_price)}.")
    if len(ranked) > 1:
        second = ranked[1]
        gap = (second.leveled_price - win.leveled_price) / win.leveled_price
        reasons.append(f"Runner-up: {second.vendor_id} at {money(second.leveled_price)} ({gap:+.1%}).")
        # Would the winner change if every estimate were zero, or double? Worst case for the winner:
        # its own estimates doubled, a rival's at zero.
        rivals = [b.vendor_id for b in ranked[1:] if b.leveled_price_low < win.leveled_price_high]
        for b in (b for b in ranked[1:] if b.vendor_id in rivals):
            room = win.leveled_price - known(b)
            if b.estimates and room > 0:
                held = f", if {win.vendor_id}'s unpriced items cost what we estimate" if win.estimates else ""
                reasons.append(f"{b.vendor_id} would beat {win.vendor_id} if the items it doesn't price "
                               f"({names(b.estimates)}) cost less than {money(room)} together{held}; "
                               f"we estimate {money(sum(b.estimates.values()))}.")
            if win.estimates:
                held = f", if {b.vendor_id}'s unpriced items cost what we estimate" if b.estimates else ""
                reasons.append(f"{win.vendor_id} stays ahead of {b.vendor_id} only while the items it doesn't "
                               f"price ({names(win.estimates)}) cost under {money(b.leveled_price - known(win))} "
                               f"together{held}; we estimate {money(sum(win.estimates.values()))}.")
        if rivals:
            problems.append(f"The winner depends on prices no bid gives: {', '.join(rivals)} could beat "
                            f"{win.vendor_id} once those items are priced; send the vendor questions first")
        # A near tie is a decision for a person even when no estimate is involved.
        close = [b.vendor_id for b in ranked[1:] if b.leveled_price - win.leveled_price <= TIE * win.leveled_price]
        if close:
            problems.append(f"{names(close)} {'is' if len(close) == 1 else 'are'} within {TIE:.0%} of "
                            f"{win.vendor_id}'s leveled price, too close to call on price alone; a person decides")
            rivals += [v for v in close if v not in rivals]
        if not rivals:
            reasons.append(f"{win.vendor_id} stays cheapest with every estimate at zero or doubled.")
    else:
        problems.append(f"{win.vendor_id} is the only bid that can be ranked, so there is no other price to "
                        "compare it with; a person decides whether to award it or ask for more bids")
    # Warranty is never priced, so a bid without one can look cheapest only because it leaves it out.
    if win.scope.get("warranty") != "included":
        said = {"excluded": "excludes", "not_mentioned": "doesn't mention", "unclear": "is unclear about"}
        problems.append(f"{win.vendor_id} {said.get(win.scope.get('warranty'), 'may not include')} the "
                        "manufacturer's warranty, which this agent can't price; confirm it before awarding")
    # Taxes are never estimated (the rate depends on where the project is), so a bid whose price
    # includes tax looks dearer than one that leaves it out.
    tax = {"excluded": "excludes tax", "not_mentioned": "doesn't mention tax", "unclear": "is unclear about tax"}
    taxed = [b for b in ranked[1:] if b.scope.get("taxes") == "included"]
    if taxed and win.scope.get("taxes") != "included":
        closest = taxed[0]
        gap = (closest.leveled_price - win.leveled_price) / win.leveled_price
        problems.append(f"{names(b.vendor_id for b in taxed)} include{'s' if len(taxed) == 1 else ''} tax in "
                        f"the price but {win.vendor_id} {tax.get(win.scope.get('taxes'), 'may not')}; add tax at the project's rate "
                        f"before comparing: {win.vendor_id} stays cheaper than {closest.vendor_id} only if tax on "
                        f"its price is under {gap:.1%}")
    elif win.scope.get("taxes") == "included" and (untaxed := [b.vendor_id for b in ranked[1:]
                                                                if b.scope.get("taxes") != "included"]):
        reasons.append(f"{win.vendor_id}'s price includes tax and {names(untaxed)}'s may not, so "
                       f"{win.vendor_id}'s lead is likely bigger than shown.")
    # Spec status of every bid that could still win, not only the leader's: a runner-up that needs
    # review might win once the missing prices come in.
    contenders = [win, *(b for b in ranked[1:] if b.vendor_id in rivals)]
    if win.spec_verdict == "needs_review":
        problems.append(f"{win.vendor_id}'s spec compliance needs review")
    review = [b.vendor_id for b in contenders[1:] if b.spec_verdict == "needs_review"]
    if review:
        problems.append(f"{names(review)} could still win, and {'its' if len(review) == 1 else 'their'} "
                        "spec compliance needs review too")
    unchecked = [b.vendor_id for b in contenders if b.spec_verdict is None]
    if unchecked:
        reasons.append(f"Spec compliance wasn't checked for {names(unchecked)}.")
    rivals += [b.vendor_id for b in doubtful if b.vendor_id not in rivals and b.vendor_id != win.vendor_id]
    return win.vendor_id, reasons, problems, rivals


def _questions(read: _Read, item_id: str, decisive: bool, spec_asks: list[str]) -> VendorQuestions | None:
    """What this bid leaves out, leaves unclear or doesn't price, as questions for the vendor, plus a draft email.

    Built by code from the findings, so it only points at gaps and never guesses answers."""
    if read.error:  # our side couldn't read the file; there is nothing to ask the vendor yet
        return None
    ex, asks = read.extract, []
    said = read.price_change_quote or ex.price_quote
    if ex.base_price is None:
        asks.append("Please confirm a firm total price for the base scope.")
    elif read.leveled.price_issue and said:
        asks.append(f'Please confirm a firm total price for the base scope. Your bid says "{said.text}" '
                    f"(page {said.page}), and we couldn't take the total from it.")
    if ex.lead_time_weeks_max is None:
        asks.append("What is your lead time after approval of drawings?")
    elif read.leveled.lead_time_weeks_max is None and ex.lead_time_quote:
        asks.append(f'What is your lead time in weeks after approval of drawings? Your bid says '
                    f'"{ex.lead_time_quote.text}" (page {ex.lead_time_quote.page}).')
    if read.leveled.validity_days is None:
        asks.append("How many days is your price valid?")
    for name, item in read.scope.items():
        desc = SCOPE[name][0]
        cost = " If not, what would it cost to add?" if name in read.leveled.estimates else ""
        if item.status == "not_mentioned":
            asks.append(f"Does your price include {desc}? Your bid doesn't mention it.{cost}")
        elif item.status == "unclear":
            said = f' Your bid says "{item.quote.text}" (page {item.quote.page}).' if item.quote else ""
            asks.append(f"Does your price include {desc}?{said} Please confirm either way.{cost}")
        elif item.status == "excluded" and name in read.leveled.estimates:
            asks.append(f"Your bid excludes {desc}. What would it cost to add it?")
    if not asks and not spec_asks:
        return None
    numbered = lambda qs, start: "\n".join(f"{i}. {q}" for i, q in enumerate(qs, start=start))  # noqa: E731
    sections = []
    if asks:
        sections.append(("About your bid:\n\n" if spec_asks else "") + numbered(asks, 1))
    if spec_asks:  # written by the spec compliance agent from the spec and the vendor's datasheets
        sections.append("About your product's compliance with the specification:\n\n"
                        + numbered(spec_asks, len(asks) + 1))
    email = (f"Subject: {item_id}: questions about your bid ({read.doc.path.name})\n\n"
             f"Hello,\n\nThank you for your bid for item {item_id}. Before we compare it with other bids, "
             f"please answer the following:\n\n" + "\n\n".join(sections)
             + "\n\nA short reply or a revised bid is fine.\n\nRegards,\n[Your name]")
    return VendorQuestions(vendor_id=read.file.vendor_id, affects_recommendation=decisive,
                           questions=[*asks, *spec_asks], email=email)


def run(inp: Input) -> AgentOutput[Result]:
    started = time.perf_counter()
    rates = {name: inp.allowance_rates.get(name, rate) for name, (_, rate) in SCOPE.items()}
    problems: list[str] = []
    # Two files with the same vendor and revision: either two vendors share an ID or a revision number
    # is missing. Either way we can't tell which is current, so a person checks the input.
    seen: dict[tuple[str, int], list[str]] = {}
    for b in inp.bids:
        seen.setdefault((b.vendor_id, b.revision), []).append(Path(b.path).name)
    for (vendor, revision), files in seen.items():
        if len(files) > 1:
            problems.append(f"{vendor} has {len(files)} bid files with revision {revision} ({', '.join(files)}); "
                            "give each its own revision number, or its own vendor ID if they are different vendors")

    def read_bid(number: int, b: BidFile) -> tuple[Document, Extract, list[LLMResult], str | None, str | None]:
        """Load and extract one bid. A missing file or a failed model call flags this bid, not the run."""
        doc_id = f"BID-{b.vendor_id}-R{b.revision}"
        doc_id += f"-{number}" if len(seen[(b.vendor_id, b.revision)]) > 1 else ""  # keep doc IDs unique
        try:
            doc = load(b.path, doc_id=doc_id)
        except Exception as error:
            return Document(doc_id, Path(b.path), []), _unread(), [], None, f"{type(error).__name__}: {str(error)[:200]}"
        try:
            extract, made, note = _extract(doc, inp.item_id)
            return doc, extract, made, note, None
        except Exception as error:
            return doc, _unread(), [], None, f"the model call failed ({type(error).__name__}: {str(error)[:200]})"

    with ThreadPoolExecutor(max_workers=4) as pool:  # one model call per bid file, in parallel
        loaded = list(pool.map(read_bid, range(1, len(inp.bids) + 1), inp.bids))
    docs = [doc for doc, *_ in loaded]
    calls = [call for _, _, made, _, _ in loaded for call in made]
    self_corrections = [note for *_, note, _ in loaded if note]

    by_vendor: dict[str, list[_Read]] = {}
    for bid_file, (doc, extract, _, _, error) in zip(inp.bids, loaded):
        read = _Read(bid_file, doc, extract, _scope_by_name(extract), error=error)
        by_vendor.setdefault(bid_file.vendor_id, []).append(read)

    for versions in by_vendor.values():
        versions.sort(key=lambda r: r.file.revision)
        for old, new in zip(versions, versions[1:]):
            if new.extract.amends_previous and not old.error and old.file.revision != new.file.revision:
                _carry_over(old, new)
    # Prices each vendor's newest bid gives for items it excludes; used for other vendors that don't
    # price the same item, in the same currency. A vendor that fails spec compliance still shows what the item costs.
    quoted = {vendor: _quoted_adders(v[-1].scope, rates, v[-1].doc) for vendor, v in by_vendor.items()
              if v[-1].extract.base_price is not None}
    currency = {vendor: _checked_currency(v[-1].extract, v[-1].doc) for vendor, v in by_vendor.items()}

    findings, revisions = [], []
    for vendor, versions in by_vendor.items():
        references = {v: adders for v, adders in quoted.items() if v != vendor and adders
                      and not (currency[v] and currency[vendor] and currency[v] != currency[vendor])}
        for number, read in enumerate(versions):
            read.leveled = _level(read.file, read.doc, read.extract, read.scope, rates, references,
                                  inp.spec_verdicts.get(vendor), read.carried,
                                  docs=[v.doc for v in versions[number::-1]], model_doc=read.model_doc)
            read.leveled.price_issue = _price_issue(read, versions[number - 1] if number else None)
        if versions[0].extract.amends_previous:
            findings.append(_finding(vendor, "revision", "missing", f"{versions[0].file.path} only amends an "
                                     "earlier bid that wasn't provided; add it so unchanged terms can be "
                                     "carried over.", 0.75, [], needs_human=True))
        findings += _findings(versions[-1])
        old, new = versions[-2:] if len(versions) > 1 else (None, None)
        if old and not old.error and not new.error and old.file.revision != new.file.revision:
            change, finding = _compare(old, new)
            revisions.append(change)
            findings += [finding] if finding else []
    # Check every quote against its bid. Findings about items a bid never mentions have nothing to check.
    verify([f for f in findings if f.status != "missing" or f.evidence], {d.doc_id: d for d in docs})

    bids = sorted((v[-1].leveled for v in by_vendor.values()),
                  key=lambda b: (b.leveled_price is None, b.leveled_price or 0))
    winner, reasons, more, rivals = _recommend(bids)
    problems += more
    strays = sorted((set(inp.spec_verdicts) | set(inp.spec_questions) | set(inp.spec_documents))
                    - set(by_vendor))
    if strays:  # e.g. the spec agent was run with "VA" and the bids say "V-A": that verdict would be lost
        problems.append(f"Spec results were given for {', '.join(strays)}, which has no bid; "
                        "check the vendor IDs match between the agents")
    # Is each spec result about the product this vendor bid? It matters for bids that could win, and for
    # bids left out for failing spec compliance: a check of the wrong product could exclude them unfairly.
    matters = {winner, *rivals, *(v for v, verdict in inp.spec_verdicts.items() if verdict == "fails")}
    unmatched = [v for v in by_vendor if v in inp.spec_verdicts and v not in inp.spec_documents]
    for vendor, versions in by_vendor.items():
        if vendor not in inp.spec_documents:
            continue
        read = versions[-1]
        models = read.leveled.model_numbers
        if not models:
            reasons.append(f"{vendor}'s bid names no model number, so we couldn't confirm its spec check "
                           "used the right datasheets.")
        elif (why := _product_mismatch(vendor, models, inp.spec_documents[vendor])) and vendor in matters:
            problems.append(why)
        elif why:
            reasons.append(why + ".")
    if unmatched:
        reasons.append(f"The datasheets behind the spec results for {', '.join(unmatched)} weren't given, so we "
                       "couldn't confirm they describe the products bid.")
    flagged = [f.topic for f in findings if f.needs_human and f.topic.startswith(f"{winner}/")]
    if flagged:
        problems.append(f"Some of {winner}'s own facts need checking first")
    reasons.append("Prices come from the bids wherever a bid gives one; anything else is an estimate, "
                   "labeled with its source and tested at zero and double.")
    findings.append(Finding(
        finding_id="", topic="recommendation", status="unclear" if problems or not winner else "complies",
        found=winner, explanation=reasons[0] if winner else "; ".join(problems),
        confidence=0.5 if problems else 0.9, needs_human=bool(problems), evidence=[],
    ))
    for number, finding in enumerate(findings, start=1):
        finding.finding_id = f"F-{number}"

    # A vendor that fails spec compliance can't win, so it gets no questions. Spec questions count as
    # decisive for any bid that could still win: if it turns out not to comply, it drops out.
    contenders = {winner, *rivals}
    questions = [q for v, versions in by_vendor.items() if inp.spec_verdicts.get(v) != "fails"
                 if (q := _questions(versions[-1], inp.item_id,
                                     v in rivals or (v == winner and bool(rivals))
                                     or versions[-1].extract.base_price is None
                                     or (bool(inp.spec_questions.get(v)) and v in contenders),
                                     inp.spec_questions.get(v, [])))]

    llm = (LLMResult(None, calls[0].model, sum(c.cost_usd for c in calls), sum(c.seconds for c in calls),
                     sum(c.tokens_in for c in calls), sum(c.tokens_out for c in calls))
           if calls else None)
    result = Result(bids=bids, recommended_vendor_id=winner, reasons=reasons, revisions=revisions,
                    allowance_rates={n: r for n, r in rates.items() if r}, questions=questions,
                    self_corrections=self_corrections)
    output = build_output("bid_leveler", inp.project_id, inp.item_id, findings, result, started, llm)
    if problems:
        output.human_reason = "; ".join(problems) + ". " + (output.human_reason or "")
    return output


if __name__ == "__main__":
    output = run(Input.model_validate_json(Path(sys.argv[1]).read_text()))
    print(output.model_dump_json(indent=2))
