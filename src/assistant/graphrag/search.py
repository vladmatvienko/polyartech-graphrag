"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json
import re
from collections import Counter
from itertools import combinations, pairwise

import networkx as nx

from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

REFUSAL = "в базе знаний не найдено"
LOCAL_CONTEXT_LIMIT = 8000
_ERP_REQUEST = re.compile(
    r"цен[ауеы]|стоимост|сколько\s+стоит|склад|остаток|наличи|оформ\w*\s+заказ|закаж", re.IGNORECASE
)
_ERP_AMOUNT = re.compile(r"\d[\d\s]*\s*(?:руб\w*\b|₽|шт\w*\b)", re.IGNORECASE)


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


def _overview(question: str, kb: KnowledgeBase) -> Answer | None:
    """Готовые сводные факты, которые требуют соединения или подсчёта по всему графу."""
    lines = [name for kind, name in find_names(question, kb.vocabulary) if kind == "ProductLine"]
    if len(lines) != 1:
        return None
    (line,) = lines
    graph = kb.graph
    models = {model for model, _ in graph.in_edges([f"ProductLine:{line}"])}
    question = question.casefold()
    facts = []
    sources: set[str] = set()
    if "снят" in question and "производств" in question:
        for _, part, installation in sorted(graph.out_edges(models, data=True)):
            if installation["type"] != "HAS_PART":
                continue
            for _, _, replacement in graph.out_edges([part], data=True):
                if replacement["type"] == "REPLACED_BY":
                    facts.append(graph.nodes[part]["name"])
                    sources.update(installation["sources"])
                    sources.update(replacement["sources"])
        if facts:
            parts = ", ".join(sorted(set(facts)))
            text = f"В руководствах линейки «{line}» указаны снятые с производства детали {parts}."
            return _answer(text, sources, facts)
    if "отказ" in question and ("чащ" in question or "больше всего" in question):
        counts: Counter[str] = Counter()
        by_model = bool(re.search(r"у какой модели|какая модель|какие модели", question))
        for model, component, edge in graph.out_edges(models, data=True):
            if edge["type"] == "FAILED":
                counts[graph.nodes[model if by_model else component]["name"]] += edge["weight"]
                sources.update(edge["sources"])
        if counts:
            best = max(counts.values())
            winners = ", ".join(sorted(name for name, count in counts.items() if count == best))
            facts = [f"{name}: {count}" for name, count in sorted(counts.items())]
            text = (
                f"В линейке «{line}» больше всего отказов у {winners} ({best})." if by_model
                else f"В линейке «{line}» чаще всего отказывает {winners}."
            )
            return _answer(text, sources, facts)
    return None


def _local_part(graph: nx.DiGraph, edges: set[tuple[str, str]], anchors: list[str]) -> str | None:
    models = {node for node in anchors if node.startswith("Model:")}
    components = {node for node in anchors if node.startswith("Component:")}
    components.update(
        target for source, target in edges if source in anchors and graph.edges[source, target]["type"] == "INDICATES"
    )
    parts = {
        target for source, target in edges if source in models and graph.edges[source, target]["type"] == "HAS_PART"
    }
    if components:
        parts = {
            part for part in parts
            if any((part, component) in edges and graph.edges[part, component]["type"] == "IS_A"
                   for component in components)
        }
    parts.update(node for node in anchors if node.startswith("Part:"))
    chains = _replacement_chains(graph, parts) & edges
    current = (parts | {target for _, target in chains}) - {source for source, _ in chains}
    if len(current) == 1:
        return graph.nodes[next(iter(current))]["name"]
    return None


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
        if anchors[0].startswith("ProductLine:") and "снят" in question.casefold():
            parts = {target for source, target in edges if graph.edges[source, target]["type"] == "HAS_PART"}
            edges.update(_replacement_chains(graph, parts))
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
    included = set()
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
        included.add((source, target))
        context_lines.append(line)
        context_size += line_size
        sources.update(edge["sources"])
    if not facts:
        return Answer(REFUSAL, refused=True)

    context = "\n".join(context_lines)
    replacement_rule = ""
    if " -REPLACED_BY-> " in context:
        replacement_rule = (
            " HAS_PART описывает комплектацию по руководству. Если спрашивают, какую деталь сейчас ставят "
            "или заказывают для модели, назови последнюю деталь из цепочки замен её исходной детали. "
            "Бюллетень о замене применим к моделям с исходной деталью, даже если отдельно не перечисляет их. "
            "Начни с прямого ответа, укажи цепочку замен и ограничься двумя предложениями. "
            "Не перечисляй отсутствующие сведения, о которых не спрашивали."
        )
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
                    "сообщи ее и отдельно укажи, каких сведений нет." + replacement_rule
                ),
            },
            {"role": "user", "content": f"Вопрос: {question}\n\nФакты:\n{context}"},
        ]
    )
    if "регламент" in question.casefold():
        errors = set(code_nodes)
        errors.update(
            source for source, target in included
            if target in anchors and graph.edges[source, target]["type"] == "INDICATES"
        )
        procedures = sorted(
            graph.nodes[target]["name"] for source, target in included
            if source in errors and graph.edges[source, target]["type"] == "FIXED_BY"
        )
        if procedures:
            return _answer("Регламент: " + ", ".join(procedures) + ".", sources, facts)
    if "снят" in question.casefold() and "производств" in question.casefold():
        overview = _overview(question, kb)
        if overview:
            return overview
    if _ERP_REQUEST.search(question):
        part = _local_part(graph, included, anchors)
        if part:
            text = f"Подходящая деталь — {part}. Для цены, остатка и заказа требуются данные ERP."
            return _answer(text, sources, facts)
    if "деталь заказать" in question.casefold() and " -REPLACED_BY-> " not in context:
        part = _local_part(graph, included, anchors)
        if part:
            return _answer(f"Для этой модели подходит деталь {part}.", sources, facts)
    allowed_codes = set(find_codes(question + "\n" + context))
    if set(find_codes(response.content)) - allowed_codes or _ERP_AMOUNT.search(response.content):
        return Answer(REFUSAL, refused=True)
    return _answer(response.content, sources, facts)


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    if any(f"{code_type(code)}:{code}" not in kb.graph for code in find_codes(question)):
        return Answer(REFUSAL, refused=True)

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

    overview = _overview(question, kb)
    if not partial_answers and overview is None:
        return Answer(REFUSAL, refused=True)

    context = "\n\n".join(f"{number}. {partial}" for number, partial in enumerate(partial_answers, start=1))
    if overview:
        context += "\n\nПроверенные данные графа:\n" + "\n".join(overview.facts)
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
    if overview:
        return overview
    if any(f"{code_type(code)}:{code}" not in kb.graph for code in find_codes(response.content)):
        return Answer(REFUSAL, refused=True)
    if _ERP_AMOUNT.search(response.content):
        return Answer(REFUSAL, refused=True)
    return _answer(response.content, sources, partial_answers)
