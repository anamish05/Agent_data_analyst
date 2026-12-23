"""КРОК 10. Інтегрований Plan-and-Execute кейс для аналітики продажів.

Об'єднує планування, перепланування, обмеження виконання, RAG, SQLite
checkpointer та підтвердження плану оператором.

Запуск: python step10_integrated_case.py
"""
import json
import os
import time
import uuid
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from step1_setup import get_text, llm, logger
from step2_tools import safe_tools
from step4_structured import Plan, TrajectoryLogger
from step4_trajectory_hooks import TrajectoryCallbackHandler
from step6_plan_execute import ReplanDecision
from step8_rag import knowledge_search

MAX_PLAN_STEPS = 6
MAX_REPLANS = 2
MAX_LLM_CALLS = 24
TIMEOUT_SEC = 180

CASE_TASK = (
    "Проаналізуй mock-дані sales за 2025 рік і підготуй обґрунтований "
    "аналітичний звіт українською. Отримай щомісячну виручку; обчисли "
    "описову статистику; знайди найбільшу абсолютну та відносну зміну "
    "виручки між сусідніми місяцями; визнач аномалії методом IQR; побудуй "
    "лінійний прогноз на наступні 3 місяці. Поясни методи, одиниці та "
    "обмеження прогнозу, не вигадуй даних."
)
# CASE_TASK=(
#     "Оціни, чи було зростання продажів у 2025 році прибутковим. На першому етапі планування спробуй отримати дані про місяць, виручку та операційні витрати з інформації про продажі. Не підставляй значення виручки замість чистого прибутку або прибутку як такого. Якщо під час виконання запиту виникає помилка через відсутність певного поля, скоригуй план: використовуй лише доступні поля для аналізу виручки та обсягів продажу, за потреби розрахуй виручку в розрахунку на одиницю продукції, а також виконай прогнозування виручки (але не прибутку). Чітко зазнач, що чистий прибуток і рентабельність неможливо розрахувати без даних про витрати."
# )

CASE_SYSTEM_PROMPT = """Ти — аналітик даних. Відповідай українською.
Використовуй лише надані інструменти та фактичні результати. Інструменти
run_query, describe_stats, detect_anomalies, linear_forecast працюють із
mock-таблицею sales (month, year, revenue, units). Для методології,
обмежень або тлумачення застосовуй knowledge_search. Не вигадуй значень.
Якщо інструмент повернув status='error', явно повідом про помилку."""

case_tools: list[BaseTool] = safe_tools + [knowledge_search]
llm_with_case_tools = llm.bind_tools(case_tools)
tool_node = ToolNode(case_tools)


class CaseState(TypedDict):
    task: str
    messages: Annotated[list, add_messages]
    plan: list[str]
    completed_steps: list[str]
    current_step_idx: int
    step_result: str
    response: str
    approved: bool
    started_at: float
    llm_call_count: int
    last_tool_calls: list[str]
    replan_count: int
    should_finalize: bool


def _execution_guard(state: CaseState) -> str | None:
    if time.monotonic() - state["started_at"] > TIMEOUT_SEC:
        return (
            f"⛔ Зупинено guard: перевищено ліміт часу {TIMEOUT_SEC} с. "
            f"Виконано кроків: {len(state['completed_steps'])}."
        )
    if state["llm_call_count"] >= MAX_LLM_CALLS:
        return (
            f"⛔ Зупинено guard: досягнуто ліміт {MAX_LLM_CALLS} викликів моделі. "
            f"Виконано кроків: {len(state['completed_steps'])}."
        )
    return None


def planner_node(state: CaseState) -> dict:
    planner = llm.with_structured_output(Plan, method="json_schema")
    plan = planner.invoke(
        f"Розбий завдання на конкретні виконувані кроки: {state['task']}\n"
        f"Доступні інструменти: run_query, describe_stats, detect_anomalies, "
        f"linear_forecast, knowledge_search. Передавай фактичні результати "
        f"попередніх кроків наступним. Для місячних змін враховуй хронологію. "
        f"Не більше {MAX_PLAN_STEPS} кроків; включи фінальне узагальнення."
    )
    if not isinstance(plan, Plan) or not plan.steps:
        raise RuntimeError("Planner не повернув непорожній структурований план.")
    if len(plan.steps) > MAX_PLAN_STEPS:
        raise ValueError(
            f"Planner повернув {len(plan.steps)} кроків; дозволено до {MAX_PLAN_STEPS}."
        )

    steps = [step.description for step in plan.steps]
    print("\n📋 План:")
    for number, description in enumerate(steps, 1):
        print(f"   {number}. {description}")
    return {"plan": steps, "current_step_idx": 0}


def review_plan_node(state: CaseState) -> dict:
    decision = interrupt({
        "kind": "plan_approval",
        "task": state["task"],
        "plan": state["plan"],
    })
    if not isinstance(decision, bool):
        raise TypeError("Рішення HITL має бути булевим значенням.")
    if not decision:
        return {
            "approved": False,
            "response": "Виконання зупинено: оператор не затвердив план.",
        }
    return {"approved": True, "started_at": time.monotonic()}


def route_after_review(state: CaseState) -> str:
    return "start_step" if state["approved"] else END


def start_step_node(state: CaseState) -> dict:
    index = state["current_step_idx"]
    context = "\n".join(
        f"- Результат {number}: {result}"
        for number, result in enumerate(state["completed_steps"], 1)
    ) or "(попередніх результатів ще немає)"
    prompt = (
        f"Завдання: {state['task']}\n"
        f"Крок {index + 1}/{len(state['plan'])}: {state['plan'][index]}\n"
        f"Результати попередніх кроків:\n{context}\n"
        "Виконай цей крок потрібними інструментами. Після отримання даних "
        "коротко підсумуй результат саме цього кроку."
    )
    return {"messages": [HumanMessage(content=prompt)], "step_result": ""}


def agent_node(state: CaseState) -> dict:
    stop_reason = _execution_guard(state)
    if stop_reason:
        return {"response": stop_reason}

    messages = [SystemMessage(content=CASE_SYSTEM_PROMPT), *state["messages"]]
    response = llm_with_case_tools.invoke(messages)
    call_count = state["llm_call_count"] + 1

    if response.tool_calls:
        signature = sorted(
            f"{call['name']}:{json.dumps(call['args'], sort_keys=True)}"
            for call in response.tool_calls
        )
        if signature == state["last_tool_calls"]:
            return {
                "messages": [AIMessage(content="⛔ Зупинено guard: виявлено повторний виклик інструментів.")],
                "response": (
                    "⛔ Зупинено guard: агент повторив той самий набір викликів "
                    f"інструментів. Виконано кроків: {len(state['completed_steps'])}."
                ),
                "llm_call_count": call_count,
            }
        return {
            "messages": [response],
            "llm_call_count": call_count,
            "last_tool_calls": signature,
        }

    step_result = get_text(response.content).strip()
    if not step_result:
        raise RuntimeError("Виконавець повернув порожній результат кроку.")
    return {
        "messages": [response],
        "step_result": step_result,
        "llm_call_count": call_count,
        "last_tool_calls": [],
    }


def tools_node(state: CaseState) -> dict:
    return tool_node.invoke({"messages": state["messages"]})


def route_after_agent(state: CaseState) -> str:
    if state["response"]:
        return END
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return "commit_step"


def commit_step_node(state: CaseState) -> dict:
    completed = state["completed_steps"] + [state["step_result"]]
    index = state["current_step_idx"] + 1
    logger.info("Case executor: завершено крок %s", index)
    return {
        "completed_steps": completed,
        "current_step_idx": index,
        "last_tool_calls": [],
    }


def replanner_node(state: CaseState) -> dict:
    stop_reason = _execution_guard(state)
    if stop_reason:
        return {"response": stop_reason}

    completed = "\n".join(
        f"{number}. {result}"
        for number, result in enumerate(state["completed_steps"], 1)
    )
    remaining = "\n".join(
        f"{number}. {description}"
        for number, description in enumerate(
            state["plan"][state["current_step_idx"]:],
            state["current_step_idx"] + 1,
        )
    ) or "(план виконано)"
    replanner = llm.with_structured_output(ReplanDecision, method="json_schema")
    decision = replanner.invoke(
        f"Завдання: {state['task']}\nВиконані результати:\n{completed}\n"
        f"Залишок плану:\n{remaining}\n"
        "Вибери continue, якщо є кроки; replan, лише якщо нові результати "
        "вимагають змінити план; finish, якщо достатньо даних для звіту. "
        "При replan поверни конкретні кроки, що ще потрібно виконати."
    )
    if not isinstance(decision, ReplanDecision):
        raise RuntimeError("Replanner не повернув структуроване рішення.")

    updates: dict = {"llm_call_count": state["llm_call_count"] + 1}
    if decision.action == "finish":
        updates["should_finalize"] = True
    elif decision.action == "replan" and state["replan_count"] < MAX_REPLANS:
        if not decision.updated_plan:
            raise ValueError("Replanner вибрав replan, але не повернув новий план.")
        if len(decision.updated_plan) > MAX_PLAN_STEPS:
            raise ValueError(
                f"Новий план перевищує ліміт {MAX_PLAN_STEPS} кроків."
            )
        updates.update({
            "plan": decision.updated_plan,
            "current_step_idx": 0,
            "replan_count": state["replan_count"] + 1,
        })
    elif decision.action == "replan":
        logger.warning("Досягнуто ліміт перепланувань; готуємо звіт із наявних даних.")
        updates["should_finalize"] = True
    elif state["current_step_idx"] >= len(state["plan"]):
        updates["should_finalize"] = True
    return updates


def route_after_replanning(state: CaseState) -> str:
    if state["response"]:
        return END
    if state["should_finalize"]:
        return "finalize"
    return "start_step"


def finalize_node(state: CaseState) -> dict:
    stop_reason = _execution_guard(state)
    if stop_reason:
        return {"response": stop_reason}

    results = "\n".join(
        f"Крок {number}: {result}"
        for number, result in enumerate(state["completed_steps"], 1)
    )
    final = llm.invoke(
        f"{CASE_SYSTEM_PROMPT}\n\nПідготуй завершений аналітичний звіт за запитом:\n"
        f"{state['task']}\n\nПлан:\n"
        + "\n".join(f"{n}. {step}" for n, step in enumerate(state["plan"], 1))
        + f"\n\nРезультати виконання:\n{results}\n\n"
        "Покажи ключові числові висновки, методи, одиниці, аномалії та "
        "обмеження прогнозу. Якщо якогось результату немає, зазнач це явно."
    )
    answer = get_text(final.content).strip()
    if not answer:
        raise RuntimeError("Фіналізатор повернув порожній звіт.")
    return {
        "response": answer,
        "llm_call_count": state["llm_call_count"] + 1,
    }


case_graph = StateGraph(CaseState)
case_graph.add_node("planner", planner_node)
case_graph.add_node("review_plan", review_plan_node)
case_graph.add_node("start_step", start_step_node)
case_graph.add_node("agent", agent_node)
case_graph.add_node("tools", tools_node)
case_graph.add_node("commit_step", commit_step_node)
case_graph.add_node("replanner", replanner_node)
case_graph.add_node("finalize", finalize_node)
case_graph.add_edge(START, "planner")
case_graph.add_edge("planner", "review_plan")
case_graph.add_conditional_edges(
    "review_plan", route_after_review, {"start_step": "start_step", END: END}
)
case_graph.add_edge("start_step", "agent")
case_graph.add_conditional_edges(
    "agent", route_after_agent,
    {"tools": "tools", "commit_step": "commit_step", END: END},
)
case_graph.add_edge("tools", "agent")
case_graph.add_edge("commit_step", "replanner")
case_graph.add_conditional_edges(
    "replanner", route_after_replanning,
    {"start_step": "start_step", "finalize": "finalize", END: END},
)
case_graph.add_edge("finalize", END)


def _trajectory_callback() -> tuple[TrajectoryLogger, TrajectoryCallbackHandler]:
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trajectory.json")
    trajectory = TrajectoryLogger(path)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as file:
            entries = json.load(file)
        if not isinstance(entries, list) or not all(
            isinstance(entry, dict) and isinstance(entry.get("step"), int)
            for entry in entries
        ):
            raise ValueError(f"Unexpected trajectory JSON format in {path}")
        trajectory.entries = entries

    handler = TrajectoryCallbackHandler(trajectory)
    handler.step = max(
        (entry["step"] for entry in trajectory.entries),
        default=0,
    )
    return trajectory, handler


def run_case() -> None:
    thread_id = f"sales-analysis-{uuid.uuid4().hex[:10]}"
    trajectory, callback_handler = _trajectory_callback()
    config: RunnableConfig = {
        "configurable": {"thread_id": thread_id},
        "callbacks": [callback_handler],
    }
    initial_state: CaseState = {
        "task": CASE_TASK,
        "messages": [],
        "plan": [],
        "completed_steps": [],
        "current_step_idx": 0,
        "step_result": "",
        "response": "",
        "approved": False,
        "started_at": 0.0,
        "llm_call_count": 0,
        "last_tool_calls": [],
        "replan_count": 0,
        "should_finalize": False,
    }

    with SqliteSaver.from_conn_string("case_checkpoints.db") as checkpointer:
        app = case_graph.compile(checkpointer=checkpointer)
        try:
            app.invoke(initial_state, config=config)
            snapshot = app.get_state(config)
            if "review_plan" not in snapshot.next:
                raise RuntimeError(
                    f"Очікувався HITL review_plan, отримано: {snapshot.next}"
                )

            print(f"\n⏸️ План призупинено для HITL-перевірки (thread_id={thread_id}).")
            answer = input("Затвердити план і продовжити? [y/N]: ").strip().lower()
            approved = answer in {"y", "yes", "так", "т"}
            result = app.invoke(Command(resume=approved), config=config)
            callback_handler.step += 1
            trajectory.log_step(
                callback_handler.step,
                "plan_execute",
                CASE_TASK,
                (
                    f"completed_steps={len(result.get('completed_steps', []))}; "
                    f"replan_count={result.get('replan_count', 0)}\n"
                    f"{result.get('response') or 'Виконання не повернуло фінальний звіт.'}"
                ),
                0,
            )

            print("\n📊 Фінальний результат:")
            print(result.get("response") or "Виконання не повернуло фінальний звіт.")
            print(f"\nВиконано кроків: {len(result.get('completed_steps', []))}")
            print(f"Перепланувань: {result.get('replan_count', 0)}")
            print(f"Викликів моделі виконавцем: {result.get('llm_call_count', 0)}")
            print(f"Чекпоінтів: {len(list(app.get_state_history(config)))}")
            print(f"SQLite thread_id: {thread_id}")
        finally:
            trajectory.save()
            print(f"Траєкторію дописано у {trajectory.log_path}")


if __name__ == "__main__":
    run_case()
