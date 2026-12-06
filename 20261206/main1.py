from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated, Literal, Optional
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI


# ========== 自定义 reducer：覆写（后值覆盖前值） ==========
def overwrite_reducer(old, new):
    """如果新值不为 None，就覆盖；否则保留旧值"""
    if new is None:
        return old
    return new


# ========== 状态定义 ==========
class SubTaskResult(TypedDict):
    name: str
    content: str


class State(TypedDict):
    # 对话消息：追加，多轮上下文
    messages: Annotated[list[BaseMessage], add_messages]
    # 子任务结果：覆写，子 Agent 随时更新
    subtask_a: Annotated[Optional[SubTaskResult], overwrite_reducer]
    subtask_b: Annotated[Optional[SubTaskResult], overwrite_reducer]
    subtask_c: Annotated[Optional[SubTaskResult], overwrite_reducer]
    # 主 Agent 的决策标记
    decision: Annotated[Optional[Literal["answer", "call_a", "call_b", "call_c"]], overwrite_reducer]
    final_answer: Annotated[Optional[str], overwrite_reducer]


# ========== 大模型 ==========
llm = ChatOpenAI(model="gpt-4o")


# ========== 子 Agent（从）示例 ==========
def sub_agent_a(state: State) -> State:
    """子任务 A：比如搜索/计算"""
    resp = llm.invoke([
        *state["messages"],
        {"role": "user", "content": "执行子任务A，输出简短结果"}
    ])
    return {
        "subtask_a": {"name": "A", "content": resp.content}
    }


def sub_agent_b(state: State) -> State:
    resp = llm.invoke([
        *state["messages"],
        {"role": "user", "content": "执行子任务B，输出简短结果"}
    ])
    return {
        "subtask_b": {"name": "B", "content": resp.content}
    }


def sub_agent_c(state: State) -> State:
    resp = llm.invoke([
        *state["messages"],
        {"role": "user", "content": "执行子任务C，输出简短结果"}
    ])
    return {
        "subtask_c": {"name": "C", "content": resp.content}
    }


# ========== 主 Agent（调度 + 决策） ==========
def master_agent(state: State) -> State:
    prompt = """
你是主调度 Agent。查看当前用户问题和已有的子任务结果，做决策：
可选决策：
- call_a：需要执行子任务 A
- call_b：需要执行子任务 B
- call_c：需要执行子任务 C
- answer：信息足够，直接给出最终回答

只输出一行，是上面四个值之一，不要多余文字。
"""
    decision_msg = llm.invoke([
        *state["messages"],
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"现有子任务结果：\nA:{state['subtask_a']}\nB:{state['subtask_b']}\nC:{state['subtask_c']}"}
    ])
    decision = decision_msg.content.strip()

    if decision == "answer":
        final_resp = llm.invoke([
            *state["messages"],
            {"role": "user", "content": "结合所有子任务结果，给用户最终回答"}
        ])
        return {
            "decision": "answer",
            "final_answer": final_resp.content,
            "messages": [final_resp]
        }
    return {"decision": decision}


# ========== 路由：根据主 Agent 的决策跳转到对应分支 ==========
def route_by_decision(state: State) -> Literal["sub_a", "sub_b", "sub_c", "end"]:
    d = state["decision"]
    if d == "call_a":
        return "sub_a"
    elif d == "call_b":
        return "sub_b"
    elif d == "call_c":
        return "sub_c"
    elif d == "answer":
        return "end"
    return "end"


# ========== 构建图 ==========
builder = StateGraph(State)

builder.add_node("master", master_agent)
builder.add_node("sub_a", sub_agent_a)
builder.add_node("sub_b", sub_agent_b)
builder.add_node("sub_c", sub_agent_c)

builder.add_edge(START, "master")
builder.add_conditional_edges(
    "master",
    route_by_decision,
    {
        "sub_a": "sub_a",
        "sub_b": "sub_b",
        "sub_c": "sub_c",
        "end": END
    }
)
# 子 Agent 跑完，回到主 Agent 重新评估（多轮闭环）
builder.add_edge("sub_a", "master")
builder.add_edge("sub_b", "master")
builder.add_edge("sub_c", "master")

graph = builder.compile()

# ========== 多轮对话调用示例 ==========
if __name__ == "__main__":
    user_query = "帮我综合分析几个数据"
    for event in graph.stream({"messages": [("user", user_query)]}, stream_mode="values"):
        print(event)
