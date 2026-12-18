"""Testa o contrato de avaliação sem instalar os dois estudos externos."""

from __future__ import annotations

import json

import pytest

from eval_harness.booking import evaluate_bookings

_FRIDAY = {"day": "sexta", "time": "15:00"}
_THURSDAY = {"day": "quinta", "time": "15:00"}


def _resolve(messages):
    if messages == ["Vamos marcar para quinta às 15h?", "Melhor na sexta, no mesmo horário."]:
        return _FRIDAY.copy()
    assert messages == [
        "Vamos marcar para segunda às 9h?",
        "Melhor na terça, no mesmo horário.",
        "Pode ser às 14h30?",
    ]
    return {"day": "terça", "time": "14:30"}


def _book(request, *, policy, fault, existing):
    busy = fault == "busy"
    return {
        "events": [{"id": "evt-1", **(existing if busy else request)}],
        "attempts": {"none": 1, "before_write": 2, "after_write": 2, "busy": 0}[fault],
        "writes": 0 if busy else 1,
        "status": "busy" if busy else "confirmed",
        "trace": [policy, fault],
    }


def test_same_scenarios_for_both_policies_and_trace_not_scored() -> None:
    report = evaluate_bookings(_resolve, _book)
    assert report.naive.manifest.config_hash != report.idempotent.manifest.config_hash
    assert [e.id for e in report.dataset.examples] == [
        "lost-confirmation",
        "no-fault",
        "before-write",
        "busy",
        "confirmed-move",
        "changed-time",
    ]
    for run in (report.naive, report.idempotent):
        assert run.manifest.dataset_hash == report.dataset.content_hash
        for case, row in zip(report.dataset.examples, run.results, strict=True):
            assert row.example_id == case.id
            assert row.error is None
            assert row.scores == {"booking_ok": 1.0}
            observed = json.loads(row.output)
            assert observed.pop("trace") == [run.manifest.system, case.metadata["fault"]]
            assert observed == json.loads(case.expected)


@pytest.mark.parametrize(
    ("case_id", "change"),
    [
        ("lost-confirmation", {"events": [{"id": f"evt-{i}", **_FRIDAY} for i in (1, 2)]}),
        ("confirmed-move", {"writes": 2}),
        ("confirmed-move", {"events": [{"id": "evt-2", **_FRIDAY}]}),
        ("before-write", {"attempts": 1}),
        ("no-fault", {"writes": True}),
        ("busy", {"status": "confirmed"}),
        ("busy", {"events": []}),
        ("busy", {"writes": 1}),
    ],
)
def test_one_wrong_field_fails_the_entire_case(case_id, change) -> None:
    def faulty(request, **kwargs):
        return {**_book(request, **kwargs), **change}

    run = evaluate_bookings(_resolve, faulty).idempotent
    row = next(row for row in run.results if row.example_id == case_id)
    assert row.error is None
    assert row.scores["booking_ok"] == 0.0


def test_right_calendar_does_not_hide_wrong_memory_or_change_the_next_policy() -> None:
    def faulty(request, **kwargs):
        request.update(_FRIDAY)
        result = _book(request, **kwargs)
        if kwargs["existing"] is not None:
            kwargs["existing"].clear()
        return result

    report = evaluate_bookings(lambda _: _THURSDAY.copy(), faulty)
    for run in (report.naive, report.idempotent):
        row = next(row for row in run.results if row.example_id == "busy")
        assert json.loads(row.output)["events"] == [{"id": "evt-1", **_THURSDAY}]
        assert row.scores["booking_ok"] == 0.0


def test_calendar_exception_is_not_a_zero_score_or_a_pass() -> None:
    def unavailable(request, **kwargs):
        if kwargs["fault"] == "after_write":
            raise TimeoutError("sem resposta")
        return _book(request, **kwargs)

    report = evaluate_bookings(_resolve, unavailable)
    failed, control = report.idempotent.results[:2]
    assert failed.error == "sem resposta"
    assert failed.output is None
    assert failed.scores == {}
    assert control.scores["booking_ok"] == 1.0
