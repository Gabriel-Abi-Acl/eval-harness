"""Executa os três estudos locais e registra uma reprodução offline no próprio HTML."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "index.html"
START = '<script id="results" type="application/json">'


def run() -> dict[str, Any]:
    """As dependências entre checkouts existem só nesta demonstração."""
    sys.path.insert(0, str(ROOT / "src"))
    for repo, package in (
        ("agent-memory-study", "agent_memory_study"),
        ("tool-calling-study", "tool_calling_study"),
    ):
        src = ROOT.parent / repo / "src"
        if not (src / package / "reschedule.py").is_file():
            raise SystemExit(f"Clone ou atualize {repo} ao lado de eval-harness. Veja o README.")
        sys.path.insert(0, str(src))

    from agent_memory_study.reschedule import resolve_request
    from tool_calling_study.reschedule import run_booking

    from eval_harness.booking import evaluate_bookings

    result = evaluate_bookings(resolve_request, run_booking)
    cases = []
    for example, left, right in zip(
        result.dataset.examples, result.naive.results, result.idempotent.results, strict=True
    ):
        case = {
            "id": example.id,
            "messages": example.input.splitlines(),
            "proposal": resolve_request(example.input.splitlines()[:1]),
            **example.to_canonical()["metadata"],
        }
        for policy, row in (("naive", left), ("idempotent", right)):
            if row.error or row.output is None:
                raise SystemExit(f"{example.id} / {policy} — {row.error or 'sem saída'}")
            observed = json.loads(row.output)
            if not observed["trace"] or len(observed["history"]) != len(observed["trace"]):
                raise SystemExit(f"Histórico incompleto em {example.id} / {policy}.")
            case[policy] = {**observed, "passed": row.scores["booking_ok"] == 1}
        cases.append(case)
    return {"dataset": result.dataset.content_hash, "cases": cases}


def render(page: str, report: dict[str, Any]) -> str:
    # Os dados são texto, inclusive quando uma fala contém a tag de fim de script.
    before, start, rest = page.partition(START)
    _, end, after = rest.partition("</script>")
    if not start or not end:
        raise ValueError("Bloco de resultados ausente na página da demo.")
    data = json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return before + start + "\n" + data.replace("<", r"\u003c") + "\n" + end + after


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compara sem alterar a página.")
    args = parser.parse_args()
    report = run()
    page = PAGE.read_text(encoding="utf-8")
    generated = render(page, report)
    cases = report["cases"]
    print(f"{'Cenário':18}  {'Sem chave':32}  Com chave")
    for case in cases:
        counts = []
        for policy in ("naive", "idempotent"):
            row = case[policy]
            status = "OK" if row["passed"] else "FALHA"
            counts.append(f"{status} (eventos {len(row['events'])}, gravações {row['writes']})")
        print(f"{case['id']:18}  {counts[0]:32}  {counts[1]}")
    for key, name in (("naive", "Sem chave"), ("idempotent", "Com chave")):
        print(f"{name} — {sum(c[key]['passed'] for c in cases)}/{len(cases)}")
    if not all(c["idempotent"]["passed"] for c in cases):
        raise SystemExit("A estratégia idempotente divergiu do gabarito. Página preservada.")
    if args.check and page != generated:
        raise SystemExit("A demonstração está desatualizada. Rode sem --check para atualizá-la.")
    if not args.check and page != generated:
        PAGE.write_text(generated, encoding="utf-8", newline="\n")
    print(PAGE.as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
