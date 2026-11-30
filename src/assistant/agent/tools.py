from collections.abc import Callable
from functools import wraps
from inspect import signature
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from assistant.graphrag import search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase


class _Arguments(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class _QuestionArguments(_Arguments):
    question: str = Field(min_length=1, pattern=r"\S", description="Вопрос к базе знаний.")


class _PartArguments(_Arguments):
    part_id: str = Field(pattern=r"^P-[0-9]{4}[A-Z]?$", description="Номер детали, например P-1042 или P-1042B.")


class _StockArguments(_PartArguments):
    warehouse: Literal["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]


class _OrderArguments(_StockArguments):
    qty: int = Field(gt=0, description="Количество деталей, указанное пользователем.")
    model: str = Field(pattern=r"^(AR|BZ|GS)-[0-9]{3}$", description="Код модели оборудования, например AR-210.")


_ARGUMENT_MODELS: dict[str, type[_Arguments]] = {
    "search_knowledge": _QuestionArguments,
    "summarize_topic": _QuestionArguments,
    "check_stock": _StockArguments,
    "get_price": _PartArguments,
    "create_service_order": _OrderArguments,
}


def _tool_schema(name: str, description: str) -> dict:
    parameters = _ARGUMENT_MODELS[name].model_json_schema()
    parameters.pop("title", None)
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": parameters},
    }


TOOL_SCHEMAS: list[dict] = [
    _tool_schema(
        "search_knowledge",
        "Найти факты о модели, ошибке, детали или её замене в графе знаний. Возвращает факты и документы-источники.",
    ),
    _tool_schema(
        "summarize_topic",
        "Ответить на обзорный вопрос по сводкам сообществ графа знаний, например о частых отказах узлов.",
    ),
    _tool_schema(
        "check_stock",
        "Получить остаток детали на выбранном складе и признак снятия с производства. "
        "Остаток 0 означает отсутствие запаса.",
    ),
    _tool_schema("get_price", "Получить цену детали в рублях и признак снятия с производства из ERP."),
    _tool_schema(
        "create_service_order",
        "Подготовить заказ детали в ERP по явному запросу и с указанным количеством. "
        "Без подтверждения агент вернёт предложение, заказ в ERP не создаётся.",
    ),
]


def _validated_tool(name: str, function: Callable[..., dict]) -> Callable[..., dict]:
    arguments_model = _ARGUMENT_MODELS[name]
    tool_signature = signature(function)

    @wraps(function)
    def validated(*args, **kwargs) -> dict:
        try:
            bound = tool_signature.bind(*args, **kwargs)
            arguments = arguments_model.model_validate(bound.arguments)
        except (TypeError, ValidationError) as exc:
            return {"error": f"Некорректные аргументы инструмента {name}: {exc}"}
        try:
            return function(**arguments.model_dump())
        except ErpNotFound as exc:
            return {"error": f"Данных в ERP не найдено: {exc}", "not_found": True}
        except ErpRejected as exc:
            return {"error": f"ERP отклонила запрос: {exc}"}

    return validated


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    def search_knowledge(question: str) -> dict:
        answer = search.local_search(question, kb, llm)
        return {"answer": answer.text, "facts": answer.facts, "sources": answer.sources, "refused": answer.refused}

    def summarize_topic(question: str) -> dict:
        answer = search.global_search(question, kb, llm)
        return {"answer": answer.text, "sources": answer.sources, "refused": answer.refused}

    def check_stock(part_id: str, warehouse: str) -> dict:
        return erp.get_stock(part_id=part_id, warehouse=warehouse)

    def get_price(part_id: str) -> dict:
        return erp.get_price(part_id=part_id)

    def create_service_order(part_id: str, warehouse: str, qty: int, model: str) -> dict:
        return erp.create_order(part_id=part_id, warehouse=warehouse, qty=qty, model=model)

    return {
        name: _validated_tool(name, function)
        for name, function in (
            ("search_knowledge", search_knowledge),
            ("summarize_topic", summarize_topic),
            ("check_stock", check_stock),
            ("get_price", get_price),
            ("create_service_order", create_service_order),
        )
    }
