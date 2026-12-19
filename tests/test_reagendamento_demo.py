"""Verifica também o que o visitante vê sem clonar os outros estudos."""

import json

from demo.reagendamento import PAGE, ROOT, START, render

from eval_harness.dataset import load_dataset
from eval_harness.metrics import JsonFieldAccuracy


def test_replay_matches_the_dataset_and_observed_calendar() -> None:
    html = PAGE.read_text(encoding="utf-8")
    report = json.loads(html.split(START)[1].split("</script>")[0])
    dataset = load_dataset(ROOT / "data" / "booking.v1.jsonl")
    assert report["dataset"] == dataset.content_hash
    assert html == render(html, report)
    failures = {"naive": [], "idempotent": []}
    for case, example in zip(report["cases"], dataset.examples, strict=True):
        assert case["id"] == example.id
        assert case["messages"] == example.input.splitlines()
        assert case["proposal"] == (
            {"day": "segunda", "time": "09:00"}
            if case["id"] == "changed-time"
            else {"day": "quinta", "time": "15:00"}
        )
        assert case["existing"] == example.metadata["existing"]
        assert case["title"] == example.metadata["title"]
        for policy, misses in failures.items():
            observed = case[policy]
            score = JsonFieldAccuracy().score(example, json.dumps(observed))
            assert observed["passed"] is (score == 1)
            if score != 1:
                misses.append(case["id"])
            history = observed["history"]
            assert len(history) == len(observed["trace"]) > 0
            assert history[-1] == {k: observed[k] for k in ("events", "attempts", "writes")}
            assert history[0]["writes"] == history[0]["attempts"] == 0
            if case["fault"] == "after_write":
                # Ao perder a confirmação, o efeito já existe nas duas agendas.
                assert history[2]["writes"] == history[2]["attempts"] == 1
                assert history[2]["events"] == json.loads(example.expected)["events"]
    assert failures == {"naive": ["lost-confirmation", "confirmed-move"], "idempotent": []}


def test_replay_escapes_message_text() -> None:
    message = "</script><script>alert(1)</script>"
    html = render(START + "</script>", {"message": message})
    assert html.count("</script>") == 1
    assert json.loads(html.split(START)[1].split("</script>")[0])["message"] == message
