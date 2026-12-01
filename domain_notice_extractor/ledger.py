import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class LedgerEntry:
    timestamp: str
    method: str
    run: int
    notice_id: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    notional_cost_usd: float


class Ledger:
    def __init__(self, output_dir: Path, input_cost_per_million: float = 0.0,
                 output_cost_per_million: float = 0.0) -> None:
        self.output_dir = output_dir
        self.input_cost_per_million = input_cost_per_million
        self.output_cost_per_million = output_cost_per_million
        self.entries: list[LedgerEntry] = []

    def record(self, method: str, run: int, notice_id: str, model: str,
               prompt_tokens: int, completion_tokens: int) -> LedgerEntry:
        cost = (
            prompt_tokens * self.input_cost_per_million
            + completion_tokens * self.output_cost_per_million
        ) / 1_000_000
        entry = LedgerEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            method=method,
            run=run,
            notice_id=notice_id,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            notional_cost_usd=round(cost, 10),
        )
        self.entries.append(entry)
        return entry

    def totals(self) -> dict[str, dict[str, float | int]]:
        methods = sorted({entry.method for entry in self.entries})
        return {
            method: {
                "calls": sum(entry.method == method for entry in self.entries),
                "prompt_tokens": sum(entry.prompt_tokens for entry in self.entries if entry.method == method),
                "completion_tokens": sum(entry.completion_tokens for entry in self.entries if entry.method == method),
                "notional_cost_usd": round(
                    sum(entry.notional_cost_usd for entry in self.entries if entry.method == method), 10
                ),
            }
            for method in methods
        }

    def save(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        ledger_json = self.output_dir / "ledger.json"
        ledger_json.write_text(
            json.dumps([asdict(entry) for entry in self.entries], indent=2),
            encoding="utf-8",
        )
        csv_path = self.output_dir / "ledger.csv"
        if self.entries:
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=LedgerEntry.__dataclass_fields__)
                writer.writeheader()
                writer.writerows(asdict(entry) for entry in self.entries)
