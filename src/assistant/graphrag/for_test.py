"""Извлечение и граф по всему корпусу без ещё не реализованных сообществ и агента.
"""

import json
from dataclasses import asdict
from pathlib import Path

from assistant.graphrag.extraction import extract_chunk_with_diagnostics
from assistant.graphrag.graph_builder import build_graph
from assistant.infra.chunking import load_chunks
from assistant.infra.config import Settings, make_llm
from assistant.infra.evaluation import evaluate_extraction
from assistant.infra.llm import LLMError
from assistant.infra.schemas import ExtractionResult


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def extraction_errors(gold: dict, results: list[ExtractionResult]) -> list[dict]:
    """Разбор пропусков и ложных фактов с теми же правилами optional, что у готового оценщика."""
    errors = []
    for doc_id, reference in gold.items():
        selected = [result for result in results if result.doc_id == doc_id]
        found_entities = {entity.node_id for result in selected for entity in result.entities}
        found_relations = {
            (relation.subject.node_id, relation.type, relation.object.node_id)
            for result in selected for relation in result.relations
        }
        required = {tuple(relation) for relation in reference["relations"]}
        optional = {tuple(relation) for relation in reference["optional_relations"]}
        allowed_entities = set(reference["entities"]) | {
            end for source, _, target in optional for end in (source, target)
        }
        differences = {
            "missing_entities": sorted(set(reference["entities"]) - found_entities),
            "extra_entities": sorted(found_entities - allowed_entities),
            "missing_relations": sorted(required - found_relations),
            "extra_relations": sorted(found_relations - required - optional),
        }
        if any(differences.values()):
            errors.append({"doc_id": doc_id, **differences})
    return errors


def main() -> None:
    settings = Settings.from_env()
    llm = make_llm(settings)
    chunks = load_chunks(settings.data_dir / "corpus")
    results, details = [], []
    checkpoint = settings.artifacts_dir / "for_test_extractions.json"
    try:
        for number, chunk in enumerate(chunks, start=1):
            result, diagnostics = extract_chunk_with_diagnostics(chunk, llm)
            results.append(result)
            details.append({"result": asdict(result), "diagnostics": asdict(diagnostics)})
            _write(checkpoint, {"model": llm.model, "complete": False, "chunks": details})
            print(
                f"{number}/{len(chunks)} {chunk.chunk_id}: "
                f"сущностей {len(result.entities)}, связей {len(result.relations)}, отброшено {result.dropped}",
                flush=True,
            )
    except LLMError as exc:
        raise SystemExit(f"Ошибка: {exc}. Промежуточные результаты сохранены в {checkpoint}") from exc

    graph = build_graph(results)
    _write(settings.artifacts_dir / "graph.json", {
        "graph": dict(graph.graph),
        "nodes": [{"id": node, **attrs} for node, attrs in graph.nodes(data=True)],
        "edges": [{"source": source, "target": target, **attrs} for source, target, attrs in graph.edges(data=True)],
    })
    gold = json.loads((settings.data_dir / "gold_dev.json").read_text(encoding="utf-8"))
    report = evaluate_extraction(gold, results)
    _write(settings.artifacts_dir / "eval_extraction.json", report)
    _write(settings.artifacts_dir / "for_test_extraction_errors.json", extraction_errors(gold, results))
    stats = {
        "stage": "for_test_extraction_and_graph",
        "model": llm.model,
        "chunks": len(chunks),
        "documents": len({chunk.doc_id for chunk in chunks}),
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "conflicts": graph.graph["conflicts"],
        "dropped_entities": sum(item["diagnostics"]["dropped_entities"] for item in details),
        "dropped_relations": sum(item["diagnostics"]["dropped_relations"] for item in details),
        "corrected_relations": sum(item["diagnostics"]["corrected_relations"] for item in details),
        "invalid_responses": sum(item["diagnostics"]["invalid_responses"] for item in details),
        "llm": llm.stats.as_dict(),
    }
    _write(settings.artifacts_dir / "for_test_index_stats.json", stats)
    _write(checkpoint, {"model": llm.model, "complete": True, "chunks": details})
    print("Граф готов:", json.dumps(stats, ensure_ascii=False), flush=True)
    print("Извлечение:", json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
