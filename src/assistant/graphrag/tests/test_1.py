"""Дополнительные проверки участника №1: границы FR-1/FR-2, без сети и эталонных ответов."""

import copy
import json

import pytest

from assistant.graphrag.extraction import extract_chunk, extract_chunk_with_diagnostics
from assistant.graphrag.for_test import extraction_errors
from assistant.graphrag.graph_builder import build_graph
from assistant.infra.llm import LLMError
from assistant.infra.schemas import EXTRACTION_SCHEMA, RELATION_SIGNATURES, Chunk, Entity, ExtractionResult, Relation
from assistant.infra.testing import FakeLLM


def response(entities=(), relations=()):
    return json.dumps({"entities": list(entities), "relations": list(relations)}, ensure_ascii=False)


def replacement(old="P-8001", new="P-8001B"):
    return {
        "subject_type": "Part", "subject": old, "type": "REPLACED_BY", "object_type": "Part", "object": new,
    }


def document(text="Деталь P-8001 заменена на P-8001B."):
    return Chunk("example.md#0", "example.md", text)


@pytest.mark.parametrize("bad", [
    "null", "[]", "42", '"JSON string"',
    '{"entities": [], "relations": {}}',
    '{"entities": [{"type": "Part", "name": 8001}], "relations": []}',
    '{"entities": [{"type": "Warehouse", "name": "Москва"}], "relations": []}',
    '{"entities": [], "relations": [{"subject_type": "Part"}]}',
    '{"entities": [], "relations": [{"subject_type": "Part", "subject": "P-8001", '
    '"type": "UNKNOWN", "object_type": "Part", "object": "P-8001B"}]}',
])
def test_schema_failures_retry_and_preserve_document_identity(bad):
    llm = FakeLLM([bad, response(relations=[replacement()])])
    result, diagnostic = extract_chunk_with_diagnostics(document(), llm)
    assert (result.doc_id, result.chunk_id) == ("example.md", "example.md#0")
    assert len(result.relations) == 1
    assert diagnostic.attempts == 2 and diagnostic.invalid_responses == 1
    assert len(diagnostic.errors) == 1


def test_two_bad_responses_are_not_reported_as_dropped_semantic_facts():
    result, diagnostic = extract_chunk_with_diagnostics(document(), FakeLLM(["bad", "bad"]))
    assert result.entities == result.relations == [] and result.dropped == 0
    assert diagnostic.attempts == diagnostic.invalid_responses == 2


def test_prompt_includes_all_directions_example_and_schema():
    llm = FakeLLM([response()])
    extract_chunk(document(), llm)
    request = llm.requests[0]
    system = request["messages"][0]["content"]
    assert request["json_schema"] == EXTRACTION_SCHEMA
    for kind, (subject, target) in RELATION_SIGNATURES.items():
        assert f"{kind}: {subject} -> {target}" in system
    assert "Пример текста" in system and "не заменяется" in system


def test_grounded_relation_endpoints_do_not_require_explicit_entity_entries():
    result = extract_chunk(document(), FakeLLM([response(relations=[replacement()])]))
    assert {item.node_id for item in result.entities} == {"Part:P-8001", "Part:P-8001B"}
    assert result.dropped == 0


def test_diagnostics_separate_entities_relations_and_schema_invalid_edges():
    wrong_signature = {**replacement(), "subject_type": "Model", "subject": "AR-210"}
    result, diagnostic = extract_chunk_with_diagnostics(
        document("AR-210: P-8001 заменена на P-8001B."),
        FakeLLM([response(
            entities=[{"type": "Part", "name": "P-8999"}, {"type": "Component", "name": "неизвестный узел"}],
            relations=[replacement(), replacement(new="P-8999"), wrong_signature],
        )]),
    )
    assert diagnostic.dropped_entities == 2 and diagnostic.dropped_relations == 2
    assert result.dropped == 4 and len(result.relations) == 1


def test_suffix_is_not_confirmed_by_old_part_number_alone():
    result = extract_chunk(document("Деталь P-8001."), FakeLLM([response(relations=[replacement()])]))
    assert result.entities == result.relations == [] and result.dropped == 1


def test_a_vocabulary_name_absent_from_the_chunk_is_not_proof_of_a_fact():
    relation = {
        "subject_type": "Part", "subject": "P-8001", "type": "IS_A",
        "object_type": "Component", "object": "компрессор",
    }
    result, diagnostic = extract_chunk_with_diagnostics(document(), FakeLLM([response(
        entities=[{"type": "Component", "name": "компрессор"}], relations=[relation],
    )]))
    assert result.entities == result.relations == []
    assert diagnostic.dropped_entities == diagnostic.dropped_relations == 1


@pytest.mark.parametrize(("kind", "subject_type", "subject", "target_type", "target"), [
    ("BELONGS_TO", "ProductLine", "Арктика", "Model", "AR-210"),
    ("HAS_PART", "Part", "P-8001", "Model", "AR-210"),
    ("IS_A", "Component", "компрессор", "Part", "P-8001"),
    ("INDICATES", "Component", "компрессор", "ErrorCode", "E-11"),
    ("FIXED_BY", "Procedure", "SP-101", "ErrorCode", "E-11"),
    ("SUPPLIED_BY", "Supplier", "ВентПром", "Part", "P-8001"),
    ("FAILED", "Component", "компрессор", "Model", "AR-210"),
])
def test_direction_is_normalized_only_when_endpoint_types_determine_it(
    kind, subject_type, subject, target_type, target
):
    raw = {
        "subject_type": subject_type, "subject": subject, "type": kind,
        "object_type": target_type, "object": target,
    }
    chunk = document("AR-210; P-8001; E-11; SP-101; Арктика; компрессор; ВентПром.")
    result, diagnostic = extract_chunk_with_diagnostics(chunk, FakeLLM([response(relations=[raw])]))
    relation = result.relations[0]
    assert relation.subject == Entity(target_type, target)
    assert relation.object == Entity(subject_type, subject)
    assert relation.matches_schema() and diagnostic.corrected_relations == 1 and result.dropped == 0


def test_replacement_direction_is_not_guessed_when_both_ends_are_parts():
    result, diagnostic = extract_chunk_with_diagnostics(document(), FakeLLM([response(relations=[replacement()])]))
    assert result.relations[0].subject == Entity("Part", "P-8001")
    assert result.relations[0].object == Entity("Part", "P-8001B")
    assert diagnostic.corrected_relations == 0


def test_duplicate_and_sloppy_entities_and_relations_are_canonical_and_unique():
    result = extract_chunk(
        document("Деталь р 8001 заменена на Р-8001В."),
        FakeLLM([response(
            entities=[{"type": "Part", "name": "p8001"}, {"type": "Part", "name": "P-8001"}],
            relations=[replacement(), replacement(old="р-8001", new="p8001b")],
        )]),
    )
    assert len(result.entities) == 2 and len(result.relations) == 1 and result.dropped == 0


def test_valid_empty_response_is_not_retried():
    llm = FakeLLM([response()])
    assert extract_chunk(document("Плановые работы без кодов ошибок."), llm).entities == []
    assert len(llm.requests) == 1


def test_model_unavailability_is_not_silently_counted_as_successful_empty_extraction():
    class Offline:
        def chat(self, *args, **kwargs):
            raise LLMError("сервис модели недоступен")

    with pytest.raises(LLMError, match="недоступен"):
        extract_chunk(document(), Offline())


def extracted(chunk_id, relations=(), entities=()):
    return ExtractionResult(chunk_id, chunk_id.split("#")[0], list(entities), list(relations))


OLD, NEW = Entity("Part", "P-8001"), Entity("Part", "P-8001B")


def test_graph_counts_unique_chunks_even_when_the_same_result_is_supplied_twice():
    relation = Relation(OLD, "REPLACED_BY", NEW)
    item = extracted("a.md#0", [relation, relation])
    graph = build_graph([item, item, extracted("a.md#1", [relation])])
    edge = graph.edges[OLD.node_id, NEW.node_id]
    assert edge["weight"] == 2 and edge["sources"] == ["a.md#0", "a.md#1"]


def test_graph_keeps_isolated_entities_and_relation_endpoints():
    isolated = Entity("Supplier", "ВентПром")
    graph = build_graph([extracted("a.md#0", [Relation(OLD, "REPLACED_BY", NEW)], [isolated])])
    assert set(graph) == {isolated.node_id, OLD.node_id, NEW.node_id}


def test_graph_does_not_mutate_extraction_results_and_is_json_serializable():
    results = [extracted("b.md#0", [Relation(OLD, "REPLACED_BY", NEW)], [OLD, NEW])]
    before = copy.deepcopy(results)
    graph = build_graph(results)
    json.dumps({"nodes": list(graph.nodes(data=True)), "edges": list(graph.edges(data=True))})
    assert results == before


def test_each_opposite_pair_is_counted_once_with_ties_and_independent_pairs():
    other_old, other_new = Entity("Part", "P-8002"), Entity("Part", "P-8002B")
    graph = build_graph([
        extracted("a.md#0", [Relation(OLD, "REPLACED_BY", NEW), Relation(other_old, "REPLACED_BY", other_new)]),
        extracted("b.md#0", [Relation(NEW, "REPLACED_BY", OLD), Relation(other_new, "REPLACED_BY", other_old)]),
        extracted("c.md#0", [Relation(other_old, "REPLACED_BY", other_new)]),
    ])
    assert graph.graph["conflicts"] == 2
    assert list(graph.edges) == [(other_old.node_id, other_new.node_id)]
    assert len(graph.nodes) == 4


def test_empty_graph_reports_zero_conflicts():
    graph = build_graph([])
    assert len(graph) == 0 and graph.number_of_edges() == 0 and graph.graph["conflicts"] == 0


def test_error_report_does_not_label_optional_relations_or_their_endpoints_as_false():
    reference = {"a.md": {
        "entities": [OLD.node_id],
        "relations": [],
        "optional_relations": [(OLD.node_id, "REPLACED_BY", NEW.node_id)],
    }}
    correct = extracted("a.md#0", [Relation(OLD, "REPLACED_BY", NEW)], [OLD, NEW])
    assert extraction_errors(reference, [correct]) == []
    wrong = extracted("a.md#0", [Relation(NEW, "REPLACED_BY", OLD)], [OLD, NEW])
    errors = extraction_errors(reference, [wrong])
    assert errors[0]["extra_relations"] == [(NEW.node_id, "REPLACED_BY", OLD.node_id)]
    assert errors[0]["extra_entities"] == []
