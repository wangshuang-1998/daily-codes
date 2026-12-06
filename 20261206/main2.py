from typing import TypedDict, Optional
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langchain_openai import ChatOpenAI
import sqlite3


class SqlQueryState(TypedDict):
    question: str
    intent_ok: Optional[bool]
    schema_info: Optional[str]
    sql: Optional[str]
    sql_valid: Optional[bool]
    execute_ok: Optional[bool]
    result: Optional[list]
    answer: Optional[str]
    retry_count: int


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


def intent_permission_check(state: SqlQueryState) -> SqlQueryState:
    """意图、权限校验节点"""
    q = state["question"]
    # 简单模拟：过滤删除、修改等高风险语句；真实业务对接权限系统
    forbidden = ["drop", "delete", "alter", "truncate"]
    if any(k in q.lower() for k in forbidden):
        return {"intent_ok": False}
    return {"intent_ok": True}


def schema_retrieve(state: SqlQueryState) -> SqlQueryState:
    """Schema 检索，模拟从数据库拿到表结构"""
    schema = """
    table: user
    columns: id, name, age, create_time
    """
    return {"schema_info": schema}


def sql_generate(state: SqlQueryState) -> SqlQueryState:
    """根据问题+schema 生成 SQL"""
    prompt = f"""
    根据用户问题生成安全查询 SQL，只返回 SQL：
    question: {state["question"]}
    schema: {state["schema_info"]}
    """
    sql = llm.invoke(prompt).content
    return {"sql": sql}


def multi_layer_sql_check(state: SqlQueryState) -> SqlQueryState:
    """多层 SQL 校验：语法、安全、权限、语义校验"""
    sql = state["sql"]
    # 模拟校验
    if "select" in sql.lower() and "from" in sql.lower():
        return {"sql_valid": True}
    return {"sql_valid": False}


def explain_and_run(state: SqlQueryState) -> SqlQueryState:
    """EXPLAIN + 执行 SQL，这里用 sqlite 演示"""
    sql = state["sql"]
    try:
        conn = sqlite3.connect(":memory:")
        cur = conn.cursor()
        # 模拟 explain
        cur.execute(f"EXPLAIN {sql}")
        # 执行查询
        cur.execute(sql)
        res = cur.fetchall()
        conn.close()
        return {"execute_ok": True, "result": res}
    except Exception:
        return {"execute_ok": False, "result": None}


def result_check(state: SqlQueryState) -> SqlQueryState:
    """结果校验：空结果、异常、失败判定"""
    if not state.get("execute_ok"):
        return {"result_status": "fail"}
    res = state.get("result", [])
    if not res:
        return {"result_status": "empty"}
    return {"result_status": "ok"}


def natural_language_answer(state: SqlQueryState) -> SqlQueryState:
    """把结果翻译成自然语言回答"""
    prompt = f"""
    用户问题：{state["question"]}
    sql结果：{state["result"]}
    用自然语言简洁回答用户。
    """
    ans = llm.invoke(prompt).content
    return {"answer": ans}


# 路由函数
def route_after_intent(state: SqlQueryState):
    if state["intent_ok"]:
        return "schema_retrieve"
    return END


def route_after_sql_check(state: SqlQueryState):
    if state["sql_valid"]:
        return "explain_and_run"
    # 校验失败，回到 sql 生成重试
    if state["retry_count"] < 3:
        return "sql_generate"
    return END


def route_after_result_check(state: SqlQueryState):
    s = state.get("result_status")
    if s == "ok":
        return "natural_language_answer"
    # 空/异常/失败，重试，上限 3 次
    if state["retry_count"] < 3:
        return "sql_generate"
    return END


builder = StateGraph(SqlQueryState)
builder.add_node("intent_permission_check", intent_permission_check)
builder.add_node("schema_retrieve", schema_retrieve)
builder.add_node("sql_generate", sql_generate)
builder.add_node("multi_layer_sql_check", multi_layer_sql_check)
builder.add_node("explain_and_run", explain_and_run)
builder.add_node("result_check", result_check)
builder.add_node("natural_language_answer", natural_language_answer)

builder.add_edge(START, "intent_permission_check")
builder.add_conditional_edges("intent_permission_check", route_after_intent)
builder.add_edge("schema_retrieve", "sql_generate")
builder.add_conditional_edges("multi_layer_sql_check", route_after_sql_check)
builder.add_edge("explain_and_run", "result_check")
builder.add_conditional_edges("result_check", route_after_result_check)
builder.add_edge("natural_language_answer", END)

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

# 调用示例
if __name__ == "__main__":
    input_state = {
        "question": "查询年龄大于 20 的用户数量",
        "retry_count": 0
    }
    thread = {"configurable": {"thread_id": "1"}}
    out = graph.invoke(input_state, thread)
    print(out)
