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
            number isn't in the datasheets its spec check used.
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
from shared.proof import quote_found, verify
from shared.schemas import AgentOutput, Evidence, Finding, build_output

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
    retry = ask(SYSTEM, f"{prompt}\n\n{RETRY}\n\n<previous_answer>\n{first.parsed.model_dump_json()}\n"
                        f"</previous_answer>\n\n<problems>\n{listed}\n</problems>", Extract)
    left = _problems(doc, retry.parsed)
    best = retry.parsed if len(left) < len(problems) else first.parsed
    note = f"{doc.path.name}: retried once; {len(problems) - min(len(left), len(problems))} of {len(problems)} problems fixed"
    return best, [first, retry], note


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
                                               price_quote=None, detail="The model did not report this item")
            for name in SCOPE}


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
    if ex.lead_time_weeks_max is None and prev.lead_time_weeks_max is not None:
        ex.lead_time_weeks_min, ex.lead_time_weeks_max = prev.lead_time_weeks_min, prev.lead_time_weeks_max
        ex.lead_time_quote = keep(prev.lead_time_quote)
        new.carried.append("lead_time")
    if ex.validity_days is None and prev.validity_days is not None:
        ex.validity_days = prev.validity_days
        new.carried.append("validity")
    for name, item in new.scope.items():
        before = old.scope[name]
        if item.status == "not_mentioned" and before.status != "not_mentioned":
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
    """Lower case, no commas or table separators, single spaces: '$193,500.00 |' -> '$193500.00'."""
    return " ".join(text.replace(",", "").replace("|", " ").lower().split())


def _in_quote(number: float | None, quote: Quote | None, doc: Document) -> bool:
    """True if the number appears in its quote (193500 in '$193,500.00') and the quote is copied
    exactly from the bid. The quote checker allows tiny wording differences; numbers get none."""
    if number is None or quote is None:
        return False
    source = quote._doc or doc  # a carried-over quote comes from the earlier revision
    words = _flat(quote.text)
    return _num(number) in words and any(words in _flat(page) for page in source.pages)


def _alnum(text: str) -> str:
    """Letters and digits only, lower case: 'APX-LV2000 / 480' -> 'apxlv2000480'."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _model_in(model: str, doc: Document) -> bool:
    """True if a model number is long enough to mean something and the bid really names it."""
    return len(_alnum(model)) >= 4 and any(_flat(model) in _flat(page) for page in doc.pages)


def _product_mismatch(vendor: str, models: list[str], datasheets: list[str]) -> str | None:
    """Why the datasheets the spec check used may describe a different product than the bid offers.

    Compares letters and digits only, so 'APX-LV2000-480' in a bid matches 'APX LV2000 480' in a datasheet."""
    text = _alnum(" ".join(page for path in datasheets for page in load(path).pages))
    if any(_alnum(m) in text for m in models):
        return None
    return (f"{vendor}'s bid offers {', '.join(models)}, which doesn't appear in the datasheets its spec check used "
            f"({', '.join(Path(p).name for p in datasheets)}), so that spec result may be about a different product")


def _own_price(item: ScopeItem, doc: Document) -> float | None:
    """The vendor's own price for adding an item, if the number really is in its quote and the bid."""
    price = item.price_if_added
    return price if price is not None and _in_quote(price, item.price_quote, doc) else None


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
           spec_verdict: SpecVerdict | None, carried: list[str]) -> LeveledBid:
    """references: other vendors' own prices for items, {vendor: {item: price}}."""
    base = extract.base_price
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
        base_price=base, currency=_currency(extract.currency),
        quoted_adders=adders, estimates=estimates, estimate_sources=sources,
        leveled_price=total(1) if base is not None else None,
        leveled_price_low=total(0) if base is not None else None,
        leveled_price_high=total(2) if base is not None else None,
        scope={name: item.status for name, item in scope.items()},
        lead_time_weeks_min=extract.lead_time_weeks_min, lead_time_weeks_max=extract.lead_time_weeks_max,
        validity_days=extract.validity_days,
        risky_terms=sorted({t.kind for t in extract.terms if t.risky}),
        spec_verdict=spec_verdict, carried_over=carried,
        model_numbers=[m for m in extract.model_numbers if _model_in(m, doc)],
    )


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


def _findings(read: _Read) -> list[Finding]:
    """Findings for a vendor's newest revision: price, lead time, each scope item, each term."""
    vendor, doc, ex, bid = read.file.vendor_id, read.doc, read.extract, read.leveled
    money = lambda amount: _money(ex.currency, amount)  # noqa: E731
    out = []

    if ex.base_price is None:
        out.append(_finding(vendor, "price", "missing", "No base price found, so this bid can't be ranked.",
                            0.75, [], needs_human=True))
    elif _in_quote(ex.base_price, ex.price_quote, doc):
        out.append(_finding(vendor, "price", "complies", f"Base price {money(ex.base_price)}.", 0.9,
                            _evidence(doc, ex.price_quote), found=money(ex.base_price)))
    else:
        out.append(_finding(vendor, "price", "unclear", f"Base price {money(ex.base_price)} isn't in both its "
                            "quote and the bid; check it by hand.", 0.3, _evidence(doc, ex.price_quote),
                            found=money(ex.base_price), needs_human=True))

    low, high = ex.lead_time_weeks_min, ex.lead_time_weeks_max
    if high is None:
        out.append(_finding(vendor, "lead_time", "missing", "No lead time found; ask the vendor.", 0.75, []))
    else:
        weeks = f"{low:g} to {high:g} weeks" if low is not None and low != high else f"{high:g} weeks"
        ok = _in_quote(high, ex.lead_time_quote, doc) and (low is None or _in_quote(low, ex.lead_time_quote, doc))
        out.append(_finding(vendor, "lead_time", "complies" if ok else "unclear",
                            f"Lead time {weeks}." if ok else f"Lead time {weeks} doesn't match its quote.",
                            0.9 if ok else 0.3, _evidence(doc, ex.lead_time_quote), found=weeks))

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
        if _own_price(item, doc) is not None and item.price_quote and item.price_quote.text != (item.quote and item.quote.text):
            evidence += _evidence(doc, item.price_quote)
        if item.status == "not_mentioned":
            note += " Ask the vendor to confirm."
        out.append(_finding(vendor, name, STATUS[item.status], note, CONFIDENCE[item.status],
                            evidence, found=item.detail, expected=f"{desc} included"))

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
    if not ranked:
        return None, reasons, ["No bid can be ranked"], rivals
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
        else:
            reasons.append(f"{win.vendor_id} stays cheapest with every estimate at zero or doubled.")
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
    return win.vendor_id, reasons, problems, rivals


def _questions(read: _Read, item_id: str, decisive: bool, spec_asks: list[str]) -> VendorQuestions | None:
    """What this bid leaves out, leaves unclear or doesn't price, as questions for the vendor, plus a draft email.

    Built by code from the findings, so it only points at gaps and never guesses answers."""
    ex, asks = read.extract, []
    if ex.base_price is None:
        asks.append("Please confirm a firm total price for the base scope.")
    if ex.lead_time_weeks_max is None:
        asks.append("What is your lead time after approval of drawings?")
    if ex.validity_days is None:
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
    docs = [load(b.path, doc_id=f"BID-{b.vendor_id}-R{b.revision}") for b in inp.bids]
    with ThreadPoolExecutor(max_workers=4) as pool:  # one model call per bid file, in parallel
        extracts = list(pool.map(lambda d: _extract(d, inp.item_id), docs))
    calls = [call for _, made, _ in extracts for call in made]
    self_corrections = [note for _, _, note in extracts if note]

    by_vendor: dict[str, list[_Read]] = {}
    for bid_file, doc, (extract, _, _) in zip(inp.bids, docs, extracts):
        read = _Read(bid_file, doc, extract, _scope_by_name(extract))
        by_vendor.setdefault(bid_file.vendor_id, []).append(read)

    for versions in by_vendor.values():
        versions.sort(key=lambda r: r.file.revision)
        for old, new in zip(versions, versions[1:]):
            if new.extract.amends_previous:
                _carry_over(old, new)
    # Prices each vendor's newest bid gives for items it excludes; used for other vendors that don't
    # price the same item. A vendor that fails spec compliance still shows what the item costs.
    quoted = {vendor: _quoted_adders(v[-1].scope, rates, v[-1].doc) for vendor, v in by_vendor.items()
              if v[-1].extract.base_price is not None}

    findings, revisions = [], []
    for vendor, versions in by_vendor.items():
        references = {v: adders for v, adders in quoted.items() if v != vendor and adders}
        for read in versions:
            read.leveled = _level(read.file, read.doc, read.extract, read.scope, rates, references,
                                  inp.spec_verdicts.get(vendor), read.carried)
        if versions[0].extract.amends_previous:
            findings.append(_finding(vendor, "revision", "missing", f"{versions[0].file.path} only amends an "
                                     "earlier bid that wasn't provided; add it so unchanged terms can be "
                                     "carried over.", 0.75, [], needs_human=True))
        findings += _findings(versions[-1])
        if len(versions) > 1:
            change, finding = _compare(versions[-2], versions[-1])
            revisions.append(change)
            findings += [finding] if finding else []
    # Check every quote against its bid. Findings about items a bid never mentions have nothing to check.
    verify([f for f in findings if f.status != "missing" or f.evidence], {d.doc_id: d for d in docs})

    bids = sorted((v[-1].leveled for v in by_vendor.values()),
                  key=lambda b: (b.leveled_price is None, b.leveled_price or 0))
    winner, reasons, problems, rivals = _recommend(bids)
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

    llm = LLMResult(None, calls[0].model, sum(c.cost_usd for c in calls), sum(c.seconds for c in calls))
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
