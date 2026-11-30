"""Сообщества графа и их сводки. Требование FR-3."""

from collections import Counter

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    undirected = graph.to_undirected()
    groups = nx.community.louvain_communities(undirected, weight="weight", seed=42)
    return [Community(community_id, sorted(nodes)) for community_id, nodes in enumerate(groups)]


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    nodes = sorted(community.nodes)
    edges = sorted(graph.out_edges(nodes, data=True))
    lines_by_model = {source: target for source, target, edge in edges if edge["type"] == "BELONGS_TO"}
    failures_by_model: Counter[str] = Counter()
    failures_by_line_and_component: Counter[tuple[str, str]] = Counter()
    facts = []

    for source, target, edge in edges:
        relation, weight = edge["type"], edge["weight"]
        facts.append(f"{source} -{relation}-> {target} (вес {weight})")
        if relation == "FAILED":
            failures_by_model[source] += weight
            if source in lines_by_model:
                failures_by_line_and_component[lines_by_model[source], target] += weight

    statistics = [f"Всего отказов для {model}: {count}" for model, count in sorted(failures_by_model.items())]
    statistics.extend(
        f"Отказы узла {component} в линейке {line}: {count}"
        for (line, component), count in sorted(failures_by_line_and_component.items())
    )
    context = "\n".join(
        ["Сущности сообщества:", *nodes, "Связи:", *facts, "Подсчёты по связям FAILED:", *statistics]
    )
    word_limit = 150
    response = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    f"Напиши сводку сообщества для сервисной службы «ПолярТех» объёмом до {word_limit} слов. "
                    "Опиши ключевые модели, их линейки, частые отказы и замены деталей, если они есть в данных. "
                    "Опирайся только на переданные факты и готовые подсчёты. Сохраняй коды и числа без изменений. "
                    "Вес связи FAILED равен числу фрагментов, где зарегистрирован отказ. "
                    "Связь REPLACED_BY направлена от снятой с производства детали к её замене. "
                    "Верни только текст сводки на русском языке."
                ),
            },
            {"role": "user", "content": context},
        ]
    )
    if not edges:
        return "Сущности: " + ", ".join(nodes) + ". Подтверждённых связей нет."
    return " ".join(response.content.split()[:word_limit])
