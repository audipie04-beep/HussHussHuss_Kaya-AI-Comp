"""Synthetic bids and hand-built model answers, so the bid leveler can be tested without a model call.

`Bids` writes bid files to a temporary folder and records the answer the model would give for each;
`Bids.run()` runs the agent with shared.llm.ask replaced by a lookup of those answers.
"""

import tempfile
from pathlib import Path
from unittest import mock

from agents.bid_leveler import agent as A
from shared.llm import LLMResult

# One line per scope item, all included, as a complete bid would say.
LINES = {
    "freight": "Freight to the jobsite is included.",
    "offloading": "Offloading and rigging are included.",
    "startup_testing": "Startup and testing by the manufacturer is included.",
    "training": "Owner training is included.",
    "spare_parts": "Spare fuses are included.",
    "warranty": "Warranty: 24 months from shipment, included.",
    "taxes": "Sales tax is included.",
}
PRICE = "Base price: {} USD"
LEAD = "Lead time: 30 to 32 weeks after approval of drawings."
VALIDITY = "This proposal is valid for 60 days."


def q(text: str, page: int = 1) -> A.Quote:
    return A.Quote(text=text, page=page)


def answer(price: float | None, price_line: str | None, lines: dict[str, str], statuses: dict | None = None,
           prices: dict | None = None, lead: tuple | None = (30, 32), lead_line: str | None = LEAD,
           currency: str | None = "USD", validity: int | None = 60, validity_line: str = VALIDITY,
           amends: bool = False, models: tuple = (), terms: list | None = None) -> A.Extract:
    """The answer a careful model would give: every quote copied from the bid's own lines."""
    statuses, prices = statuses or {}, prices or {}
    scope = []
    for name in A.SCOPE:
        status = statuses.get(name, "included")
        price_if_added, price_quote = prices.get(name, (None, None))
        scope.append(A.ScopeItem(scope=name, status=status, detail=status,
                                 quote=None if status == "not_mentioned" else q(lines[name]),
                                 price_if_added=price_if_added,
                                 price_quote=q(price_quote) if price_quote else None))
    if terms is None:
        terms = [A.Term(kind="payment", summary="net 30", risky=False, quote=q("Payment terms: net 30.")),
                 A.Term(kind="validity", summary="valid 60 days", risky=False, quote=q(validity_line))]
    return A.Extract(amends_previous=amends, base_price=price, currency=currency,
                     price_quote=q(price_line) if price_line else None,
                     lead_time_weeks_min=lead[0] if lead else None, lead_time_weeks_max=lead[1] if lead else None,
                     lead_time_quote=q(lead_line) if lead and lead_line else None, validity_days=validity,
                     scope=scope, terms=terms, model_numbers=list(models))


class Bids:
    """A temporary set of bid files and the model's answer for each."""

    def __init__(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.dir = Path(self._dir.name)
        self.answers: dict[str, A.Extract | Exception | list] = {}
        self.files: list[A.BidFile] = []

    def close(self) -> None:
        self._dir.cleanup()

    def write(self, name: str, text: str) -> str:
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return str(path)

    def bid(self, vendor: str, name: str, price: str = "$200,000.00", overrides: dict | None = None,
            lead_line: str = LEAD, validity_line: str = VALIDITY, extra: str = "", revision: int = 0,
            reply=None, **answer_args) -> dict[str, str]:
        """Write a complete bid and record the model's answer for it (built from its lines unless
        `reply` is given: an Extract, an Exception to raise, or a list of those, one per call)."""
        lines = dict(LINES, **(overrides or {}))
        price_line = PRICE.format(price)
        text = "\n".join([f"SYNTHETIC TEST BID {name}", price_line, lead_line, *lines.values(),
                          "Payment terms: net 30.", validity_line, extra])
        self.files.append(A.BidFile(vendor_id=vendor, path=self.write(name, text), revision=revision))
        if reply is None:
            amount = float(price.replace("$", "").replace(",", ""))
            reply = answer(amount, price_line, lines, lead_line=lead_line, validity_line=validity_line,
                           **answer_args)
        self.answers[name] = reply
        return lines

    def add(self, vendor: str, name: str, text: str, reply, revision: int = 0) -> None:
        """A bid file with any text, e.g. a revision letter."""
        self.files.append(A.BidFile(vendor_id=vendor, path=self.write(name, text), revision=revision))
        self.answers[name] = reply

    def _ask(self, system, prompt, schema):
        for name, reply in self.answers.items():
            if f'file="{name}"' in prompt:
                if isinstance(reply, list):
                    reply = reply.pop(0) if len(reply) > 1 else reply[0]
                if isinstance(reply, Exception):
                    raise reply
                return LLMResult(reply.model_copy(deep=True), "test-model", 0.0, 0.0)
        raise AssertionError("no answer recorded for this prompt")

    def run(self, **inputs):
        verdicts = inputs.pop("spec_verdicts", {b.vendor_id: "passes" for b in self.files})
        with mock.patch.object(A, "ask", self._ask):
            return A.run(A.Input(item_id="SWGR-TEST", bids=self.files, spec_verdicts=verdicts, **inputs))


def finding(output, topic: str):
    return next(f for f in output.findings if f.topic == topic)


def bid(output, vendor: str):
    return next(b for b in output.result.bids if b.vendor_id == vendor)
