"""КРОК 8. Memory та agentic RAG з ChromaDB.

База знань із 8 документів → Chroma → retriever → інструмент knowledge_search.
Головна ідея agentic RAG: пошук НЕ виконується автоматично на кожен запит,
рішення звертатись до бази знань ухвалює сам агент.

Запуск:  .venv/bin/python step8_rag.py
"""
import json
import os

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field

from step1_setup import get_text, llm
from step2_tools import safe_tools
from step3_react import SYSTEM_PROMPT

HERE = os.path.dirname(os.path.abspath(__file__))
CHROMA_DIR = os.path.join(HERE, "chroma_db")

# ── Документи бази знань аналітика ──
documents = [
    Document(
        page_content="Описова статистика стисло описує розподіл числових даних. Середнє "
                     "(mean) чутливе до викидів; медіана (median) є робастною мірою центру. "
                     "Стандартне відхилення (std) вимірює розкид, min і max задають межі.",
        metadata={"source": "analytics_methods", "topic": "descriptive_statistics"}
    ),
    Document(
        page_content="Вибір візуалізації залежить від запитання. Лінійний графік показує "
                     "зміни показника в часі; стовпчикова діаграма порівнює категорії; "
                     "гістограма показує розподіл числової змінної; scatter plot показує "
                     "зв'язок між двома числовими змінними.",
        metadata={"source": "visualization_guide", "topic": "visualizations"}
    ),
    Document(
        page_content="Z-score оцінює відстань значення від середнього у стандартних "
                     "відхиленнях; часто підозрілими вважають |z| > 2 або |z| > 3. Метод "
                     "чутливий до екстремальних значень і працює найкраще для приблизно "
                     "симетричних розподілів.",
        metadata={"source": "anomaly_detection", "topic": "z_score"}
    ),
    Document(
        page_content="IQR = Q3 - Q1. За правилом Tukey аномальними поза межами вважають "
                     "значення нижче Q1 - 1.5*IQR або вище Q3 + 1.5*IQR. Метод IQR "
                     "стійкіший до викидів, ніж z-score.",
        metadata={"source": "anomaly_detection", "topic": "iqr"}
    ),
    Document(
        page_content="Лінійний прогноз апроксимує часовий ряд прямою найменших квадратів "
                     "і продовжує оцінений тренд на майбутні періоди. Він є базовим "
                     "прогнозом, не враховує сезонність і не гарантує точності поза "
                     "діапазоном спостережень.",
        metadata={"source": "forecasting_basics", "topic": "linear_forecast"}
    ),
    Document(
        page_content="SQL-подібний SELECT обирає стовпці з таблиці; WHERE фільтрує рядки, "
                     "а GROUP BY групує їх для агрегатів SUM, AVG, COUNT, MIN і MAX. "
                     "Фільтр застосовується до групування. У цьому демо підтримується "
                     "лише одна безпечна умова-порівняння, а не повний SQL.",
        metadata={"source": "sql_basics", "topic": "sql_syntax"}
    ),
    Document(
        page_content="Plan-and-Execute розділяє аналітичну задачу на планування, виконання "
                     "інструментальних кроків і перевірку прогресу. Наприклад, спершу "
                     "агрегуйте виручку за місяцями, потім порівняйте прирости, знайдіть "
                     "аномалії і побудуйте прогноз.",
        metadata={"source": "analytics_workflow", "topic": "plan_execute"}
    ),
    Document(
        page_content="Виручка — грошовий показник, тому її одиницю (наприклад, гривні) "
                     "потрібно зберігати у звіті. Місячний приріст можна визначити як "
                     "поточна виручка мінус попередня; найбільший приріст не обов'язково "
                     "збігається з найбільшим відсотковим зростанням.",
        metadata={"source": "analytics_methods", "topic": "revenue_growth"}
    ),
]

# ── Векторне сховище ──
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vectorstore = Chroma(
    collection_name="data_analyst_knowledge",
    embedding_function=embeddings,
    persist_directory=CHROMA_DIR,
)
# Індексуємо лише один раз: інакше при кожному запуску скрипта база
# наповнюється дублікатами тих самих документів.
if vectorstore._collection.count() == 0:
    vectorstore.add_documents(documents)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


# ── RAG-інструмент ──
class RAGInput(BaseModel):
    """Вхідні дані для пошуку в базі знань аналітики."""
    query: str = Field(..., description="Пошук за темою аналітики", min_length=3)


@tool(args_schema=RAGInput)
def knowledge_search(query: str) -> str:
    """Шукає знання про статистику, візуалізації, аномалії, прогнози та SQL."""
    docs = retriever.invoke(query)
    if not docs:
        return json.dumps({"status": "not_found", "query": query})
    results = []
    for d in docs:
        results.append({
            "content": d.page_content,
            "source": d.metadata.get("source", "?"),
            "topic": d.metadata.get("topic", "?"),
        })
    return json.dumps({"status": "ok", "query": query, "results": results}, ensure_ascii=False)


# Розширений набір інструментів із RAG
rag_tools = safe_tools + [knowledge_search]
llm_with_rag_tools = llm.bind_tools(rag_tools)

RAG_SYSTEM_PROMPT = SYSTEM_PROMPT + (
    "\nТакож використовуй knowledge_search, коли потрібно пояснити статистичні "
    "методи, вибір візуалізації, детекцію аномалій, прогнозування або SQL-синтаксис."
)


def rag_agent_node(state: MessagesState) -> dict:
    """Вузол агента з RAG-можливостями."""
    messages = state["messages"]
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=RAG_SYSTEM_PROMPT)] + messages
    response = llm_with_rag_tools.invoke(messages)
    return {"messages": [response]}


# Побудова RAG-агента
rag_graph = StateGraph(MessagesState)
rag_graph.add_node("agent", rag_agent_node)
rag_graph.add_node("tools", ToolNode(rag_tools))
rag_graph.add_edge(START, "agent")
rag_graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
rag_graph.add_edge("tools", "agent")

rag_agent = rag_graph.compile()


if __name__ == "__main__":
    print(f"✅ ChromaDB: {vectorstore._collection.count()} документів у колекції "
          f"'data_analyst_knowledge'.")

    # Спершу — retriever без агента: що повертає пошук
    print("\n🔎 Прямий пошук у сховищі за запитом 'IQR аномалії':")
    for d in retriever.invoke("IQR аномалії"):
        print(f"   • [{d.metadata['topic']}] {d.page_content[:70]}...")

    test_rag_queries = [
        "Коли краще використовувати IQR замість z-score?",
        "Який графік підходить для порівняння щомісячної виручки?",
        "Покажи щомісячну виручку та поясни обмеження лінійного прогнозу.",
        "Покажи виручку sales за 2025 рік.",  # контроль: бази знань не потрібно
        "Як працюють WHERE та GROUP BY в SQL?"
    ]
    for q in test_rag_queries:
        print(f"\n{'='*60}")
        print(f"👤 {q}")
        r = rag_agent.invoke({"messages": [HumanMessage(content=q)]})
        used = [m.name for m in r["messages"] if isinstance(m, ToolMessage)]
        print(f"🔧 Інструменти: {used or '(жодного)'}")
        print(f"🤖 {get_text(r['messages'][-1].content)[:400]}")

    print("\n✅ Agentic RAG адаптовано до аналітичної бази знань.")