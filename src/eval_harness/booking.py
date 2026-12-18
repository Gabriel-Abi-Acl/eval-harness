"""Compara duas políticas de reagendamento nos mesmos cenários sintéticos."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval_harness.dataset import Dataset, Example, load_dataset
from eval_harness.hashing import canonical_json
from eval_harness.metrics import JsonFieldAccuracy
from eval_harness.runner import RunResult, run_eval
from eval_harness.systems import SystemOutput

_DATASET = Path(__file__).resolve().parents[2] / "data" / "booking.v1.jsonl"
_Resolver = Callable[[Sequence[str]], dict[str, str]]
_Booker = Callable[..., dict[str, Any]]


@dataclass(frozen=True)
class BookingEvaluation:
    dataset: Dataset
    naive: RunResult
    idempotent: RunResult


class _BookingOK(JsonFieldAccuracy):
    """O pedido, a agenda completa, as tentativas, as gravações e o status devem coincidir.

    O trace fica disponível na saída, mas o texto dos passos não participa da nota.
    """

    name = "booking_ok"

    def score(self, example: Example, output: str) -> float:
        return float(super().score(example, output) == 1.0)


@dataclass(frozen=True)
class _BookingSystem:
    name: str
    resolve_request: _Resolver
    run_booking: _Booker

    def __call__(self, example: Example) -> SystemOutput:
        request = self.resolve_request(example.input.splitlines())
        existing = example.metadata["existing"]
        # Uma gravação local não pode alterar a entrada da outra política.
        result = self.run_booking(
            request.copy(),
            policy=self.name,
            fault=example.metadata["fault"],
            existing=None if existing is None else existing.copy(),
        )
        return SystemOutput(output=canonical_json({**result, "request": request}))


def evaluate_bookings(
    resolve_request: _Resolver,
    run_booking: _Booker,
    *,
    dataset_path: str | Path = _DATASET,
) -> BookingEvaluation:
    """Injeta a memória e a agenda locais sem importar os estudos no núcleo do harness."""
    dataset = load_dataset(dataset_path)

    def run(policy: str) -> RunResult:
        system = _BookingSystem(policy, resolve_request, run_booking)
        return run_eval(dataset, system, [_BookingOK()], seed=0)

    return BookingEvaluation(dataset, run("naive"), run("idempotent"))
