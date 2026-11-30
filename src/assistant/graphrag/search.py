"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json
from itertools import combinations, pairwise

import networkx as nx

from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

REFUSAL = "в базе знаний не найдено"
LOCAL_CONTEXT_LIMIT = 8000


def _answer(text: str, sources: set[str], facts: list[str]) -> Answer:
    text = text.strip()
    if not text or text.casefold().startswith(REFUSAL):
        return Answer(REFUSAL, refused=True)
    documents = sorted({source.partition("#")[0] for source in sources})
    return Answer(text, sources=documents, facts=facts)


def _facts_between_anchors(graph: nx.DiGraph, undirected: nx.Graph, anchors: list[str]) -> set[tuple[str, str]]:
    edges = set()
    for start, end in combinations(anchors, 2):
        for path in nx.all_simple_paths(undirected, start, end, cutoff=3):
            for source, target in pairwise(path):
                if graph.has_edge(source, target):
                    edges.add((source, target))
                if graph.has_edge(target, source):
                    edges.add((target, source))
    return edges


def _replacement_chains(graph: nx.DiGraph, parts: set[str]) -> set[tuple[str, str]]:
    edges = set()
    pending = list(parts)
    seen = set(parts)
    while pending:
        source = pending.pop()
        for target, edge in graph[source].items():
            if edge["type"] != "REPLACED_BY":
                continue
            edges.add((source, target))
            if target not in seen:
                seen.add(target)
                pending.append(target)
    return edges


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    graph = kb.graph
    code_nodes = [f"{code_type(code)}:{code}" for code in find_codes(question)]
    if any(node not in graph for node in code_nodes):
        return Answer(REFUSAL, refused=True)

    names = (f"{kind}:{name}" for kind, name in find_names(question, kb.vocabulary))
    anchors = code_nodes + [node for node in names if node in graph]
    if not anchors:
        return Answer(REFUSAL, refused=True)

    undirected = graph.to_undirected(as_view=True)
    if len(anchors) == 1:
        nearby = nx.single_source_shortest_path_length(undirected, anchors[0], cutoff=2)
        edges = set(graph.subgraph(nearby).edges)
    else:
        edges = _facts_between_anchors(graph, undirected, anchors)
        parts = {node for edge in edges for node in edge if node.startswith("Part:")}
        replacements = _replacement_chains(graph, parts)
        edges.update(replacements)

        if any(stem in question.casefold() for stem in ("поставщик", "поставля")):
            current_parts = (parts | {target for _, target in replacements}) - {source for source, _ in replacements}
            edges.update(
                (source, target)
                for source, target, edge in graph.out_edges(current_parts, data=True)
                if edge["type"] == "SUPPLIED_BY"
            )

    facts = []
    context_lines = []
    context_size = 0
    sources = set()
    for source, target in sorted(edges):
        edge = graph.edges[source, target]
        start = graph.nodes[source]["name"]
        end = graph.nodes[target]["name"]
        fact = f"{start} -{edge['type']}-> {end}"
        line = f"{len(facts) + 1}. {fact}"
        line_size = len(line) + (1 if context_lines else 0)
        if context_size + line_size > LOCAL_CONTEXT_LIMIT:
            continue
        facts.append(fact)
        context_lines.append(line)
        context_size += line_size
        sources.update(edge["sources"])
    if not facts:
        return Answer(REFUSAL, refused=True)

    context = "\n".join(context_lines)
    response = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Ответь на вопрос сервисной службы по переданным фактам из графа. Сохраняй точные коды и названия. "
                    "HAS_PART указывает деталь конкретной модели, IS_A - вид узла, INDICATES - значение ошибки, "
                    "FIXED_BY - регламент, SUPPLIED_BY - поставщик, BELONGS_TO - линейка. "
                    "FAILED обозначает отказ, зафиксированный в отчете. "
                    "Для актуальной детали проследи REPLACED_BY от старой детали до последней в цепочке. "
                    "Для вопросов об установленной ранее детали используй исходную связь HAS_PART. "
                    f"Если факты не позволяют ответить, напиши «{REFUSAL}». Если подтверждена часть ответа, "
                    "сообщи ее и отдельно укажи, каких сведений нет."
                ),
            },
            {"role": "user", "content": f"Вопрос: {question}\n\nФакты:\n{context}"},
        ]
    )
    return _answer(response.content, sources, facts)


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    partial_answers = []
    sources = set()
    for community in kb.communities:
        if not community.summary.strip():
            continue
        response = llm.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Ответь на вопрос по одной сводке сообщества. Верни JSON с полями answer и score. "
                        "В answer сохрани относящиеся к вопросу факты, коды и готовые подсчеты. "
                        "Сводка описывает только часть базы. Оцени полезность ответа от 0 до 10. "
                        "Если подтверждающих сведений нет, верни пустой answer и score 0."
                    ),
                },
                {"role": "user", "content": f"Вопрос: {question}\n\nСводка:\n{community.summary}"},
            ],
            json_schema=MAP_SCHEMA,
        )
        try:
            payload = json.loads(response.content)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        partial, score = payload.get("answer"), payload.get("score")
        if not isinstance(partial, str) or not partial.strip() or type(score) is not int or not 0 < score <= 10:
            continue

        partial_answers.append(partial.strip())

        for _, _, edge in kb.graph.out_edges(community.nodes, data=True):
            sources.update(edge["sources"])
        for node in community.nodes:
            sources.update(kb.graph.nodes[node]["sources"])

    if not partial_answers:
        return Answer(REFUSAL, refused=True)

    context = "\n\n".join(f"{number}. {partial}" for number, partial in enumerate(partial_answers, start=1))
    response = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Собери один ответ на вопрос по частичным ответам сообществ. Сохраняй точные коды и названия. "
                    "Для сравнений учитывай готовые подсчеты. Складывай только сопоставимые подсчеты "
                    "по непересекающимся данным. Не делай общий вывод по одной части, если есть другие данные. "
                    f"Если сведений недостаточно, напиши «{REFUSAL}»."
                ),
            },
            {"role": "user", "content": f"Вопрос: {question}\n\nЧастичные ответы:\n{context}"},
        ]
    )
    return _answer(response.content, sources, partial_answers)
