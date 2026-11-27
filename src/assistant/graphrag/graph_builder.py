"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

import networkx as nx

from assistant.infra.schemas import ENTITY_TYPES, Entity, ExtractionResult


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф.

    Узел: идентификатор `Entity.node_id`, атрибуты `type`, `name`, `sources` (список chunk_id).
    Ребро: атрибуты `type`, `weight` (число разных чанков, где связь найдена), `sources`.
    Связи, не соответствующие схеме (`Relation.matches_schema`), отбрасываются. Если между двумя
    деталями есть `REPLACED_BY` в обе стороны, остаётся связь с большим весом, при равенстве
    отбрасываются обе. Число таких конфликтов записывается в `graph.graph["conflicts"]`.
    """
    # TODO: узлы, рёбра с весами, проверка схемы, разбор встречных замен
    graph = nx.DiGraph(conflicts=0)

    def add_entity(entity: Entity, chunk_id: str) -> None:
        if entity.node_id not in graph:
            graph.add_node(entity.node_id, type=entity.type, name=entity.name, sources=set())
        graph.nodes[entity.node_id]["sources"].add(chunk_id)

    for result in results:
        for entity in result.entities:
            if entity.type in ENTITY_TYPES:
                add_entity(entity, result.chunk_id)
        for relation in result.relations:
            if not relation.matches_schema():
                continue
            source, target = relation.subject, relation.object
            add_entity(source, result.chunk_id)
            add_entity(target, result.chunk_id)
            if not graph.has_edge(source.node_id, target.node_id):
                graph.add_edge(source.node_id, target.node_id, type=relation.type, weight=0, sources=set())
            edge = graph.edges[source.node_id, target.node_id]
            edge["sources"].add(result.chunk_id)
            edge["weight"] = len(edge["sources"])

    processed: set[frozenset[str]] = set()
    for source, target, edge in list(graph.edges(data=True)):
        if source == target or edge["type"] != "REPLACED_BY":
            continue
        pair = frozenset((source, target))
        if pair in processed or not graph.has_edge(target, source):
            continue
        reverse = graph.edges[target, source]
        if reverse["type"] != "REPLACED_BY":
            continue
        processed.add(pair)
        graph.graph["conflicts"] += 1
        if edge["weight"] <= reverse["weight"]:
            graph.remove_edge(source, target)
        if reverse["weight"] <= edge["weight"]:
            graph.remove_edge(target, source)

    for _, attrs in graph.nodes(data=True):
        attrs["sources"] = sorted(attrs["sources"])
    for _, _, attrs in graph.edges(data=True):
        attrs["sources"] = sorted(attrs["sources"])
    return graph
