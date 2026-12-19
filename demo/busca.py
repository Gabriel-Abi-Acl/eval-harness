"""Registra as quatro combinações de corte e ordenação sobre as mesmas perguntas."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "chunking-study/data/eval/v1"
OUTPUT = ROOT / "docs/busca/results.js"
PREFIX = "const evidenceData = "
SIZE = 320


def contains(chunk: dict, span: dict) -> bool:
    """Uma evidência precisa estar inteira em um único trecho selecionado."""
    return (
        chunk["doc_id"] == span["doc_id"]
        and chunk["start"] <= span["start"]
        and chunk["end"] >= span["end"]
    )


def run() -> dict[str, Any]:
    for name in ("chunking-study", "reranking-study", "rag-study"):
        src = ROOT.parent / name / "src"
        if not (src / name.replace("-", "_") / "evidence.py").is_file():
            raise SystemExit(f"Clone ou atualize {name} ao lado de eval-harness.")
        sys.path.insert(0, str(src))

    from chunking_study.evidence import build_index
    from rag_study.evidence import prepare_context
    from reranking_study.evidence import rank_evidence

    cases = list(map(json.loads, (DATA / "queries.jsonl").read_text(encoding="utf-8").splitlines()))
    indexes = {}
    for strategy in ("fixed", "sentence"):
        chunks = build_index(DATA, strategy=strategy, size=SIZE)
        pool = {c["id"]: c for c in chunks}
        texts = {key: chunk["text"] for key, chunk in pool.items()}
        indexes[strategy] = pool
        for case in cases:
            # O gabarito não participa da recuperação, da ordenação ou do prompt.
            question = case["question"]
            rows = rank_evidence(question, texts, k=5)
            variant: dict[str, Any] = {"rows": rows}
            for order in ("before", "after"):
                ranked = sorted(rows, key=lambda r, field=order: r[field])
                context = prepare_context(question, [pool[r["id"]] for r in ranked], limit=2)
                context["found"] = [
                    any(contains(pool[key], span) for key in context["ids"])
                    for span in case["passages"]
                ]
                variant[order] = context
            case[strategy] = variant
    return {"size": SIZE, "indexes": indexes, "cases": cases}


def encode(data: dict) -> str:
    body = json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return PREFIX + body + ";\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Valida o arquivo sem gravar.")
    args = parser.parse_args()
    data = run()
    content = encode(data)
    if args.check:
        if OUTPUT.read_text(encoding="utf-8") != content:
            raise SystemExit("A busca divergiu. Confira as versões dos quatro estudos.")
    else:
        OUTPUT.write_text(content, encoding="utf-8", newline="\n")
    for strategy, pool in data["indexes"].items():
        for order in ("before", "after"):
            cases = data["cases"]
            full = sum(all(q[strategy][order]["found"]) for q in cases)
            print(f"{strategy} ({len(pool)} trechos), {order}: {full}/{len(cases)} completas")


if __name__ == "__main__":
    main()
