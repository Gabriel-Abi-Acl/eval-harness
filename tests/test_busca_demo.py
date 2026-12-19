"""Valida a demonstração publicada sem instalar os três estudos vizinhos."""

import json

from demo.busca import OUTPUT, PREFIX, contains, encode


def load():
    content = OUTPUT.read_text(encoding="utf-8")
    data = json.loads(content.removeprefix(PREFIX).removesuffix(";\n"))
    assert content == encode(data)
    return data


def test_every_replay_uses_two_real_chunks_and_checks_their_offsets():
    data = load()
    assert len({q["id"] for q in data["cases"]}) == len(data["cases"]) == 48
    assert set(data["indexes"]) == {"fixed", "sentence"}
    for method, pool in data["indexes"].items():
        for q in data["cases"]:
            result = q[method]
            assert len({r["id"] for r in result["rows"]}) == 5
            for order in ("before", "after"):
                rows = sorted(result["rows"], key=lambda row, order=order: row[order])
                assert [r[order] for r in rows] == [1, 2, 3, 4, 5]
                ctx = result[order]
                assert ctx["ids"] == [r["id"] for r in rows[:2]]
                selected = [pool[key] for key in ctx["ids"]]
                assert ctx["chars"] == sum(len(c["text"]) for c in selected)
                assert q["question"] in ctx["prompt"]
                for chunk in selected:
                    assert chunk["id"] in ctx["prompt"]
                    assert chunk["text"] in ctx["prompt"]
                assert ctx["found"] == [
                    any(contains(c, span) for c in selected) for span in q["passages"]
                ]
                for span, found in zip(q["passages"], ctx["found"], strict=True):
                    if found:
                        assert span["passage"] in ctx["prompt"]


def test_reordering_can_help_or_displace_evidence():
    data = load()
    questions = {q["id"]: q for q in data["cases"]}
    assert questions["v1-q01"]["fixed"]["before"]["found"] == [False, True]
    assert questions["v1-q01"]["sentence"]["before"]["found"] == [True, True]
    for n, pair in (("12", (0, 1)), ("25", (2, 1))):
        result = questions["v1-q" + n]["sentence"]
        assert tuple(sum(result[key]["found"]) for key in ("before", "after")) == pair
    for cut, count in (("fixed", 20), ("sentence", 29)):
        for order in ("before", "after"):
            assert sum(all(q[cut][order]["found"]) for q in data["cases"]) == count
