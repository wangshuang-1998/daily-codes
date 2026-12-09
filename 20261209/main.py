import json
from typing import List, Dict, Any, TypedDict, Annotated
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END
from langchain.tools import tool
from langchain_openai import ChatOpenAI

# 本地 Ollama 兼容写法
llm = ChatOpenAI(
        model="deepseek-ai/DeepSeek-V4.1-Flash",api_key="sk-cjbkfcvpauuqohxbaawmmohrfrskjwixzeqxowgsryidtwon",
        base_url="https://api.siliconflow.cn/v1",
        temperature=1.2,
        top_p=0.9,
        extra_body={"enable_thinking": False}
)

# ---------------------- 工具 ----------------------
@tool
def get_weather(city: str) -> str:
    """获取城市天气"""
    return f"The weather in {city} is sunny."

@tool
def add_numbers(a: int, b: int) -> int:
    """两个整数相加"""
    return a + b

# 子 Agent 配置：工具分组
sub_agent_defs = [
    {"name": "weather_agent", "tools": [get_weather]},
    {"name": "calc_agent", "tools": [add_numbers]},
]

# 构建子 Agent 字典
sub_agents: Dict[str, Any] = {}
for cfg in sub_agent_defs:
    sub_agents[cfg["name"]] = create_agent(llm, cfg["tools"])
    
# print(sub_agents)

# ---------------------- 状态定义 ----------------------
class State(TypedDict):
    user_goal: str
    tasks: List[Dict[str, Any]]
    current_task: Dict[str, Any] | None
    result_summary: str

# ---------------------- 主 Agent 节点：规划 / 覆写任务列表 ----------------------
def main_planner(state: State) -> Dict[str, Any]:
    prompt = f"""
你是主调度规划器。
目标：{state['user_goal']}
当前任务列表：{json.dumps(state['tasks'], ensure_ascii=False)}
已有汇总结果：{state['result_summary']}

规则：
输出纯 JSON，不要解释。
结构：
[
  {{
    "task_id": "唯一id",
    "task_name": "任务描述",
    "agent_name": "weather_agent 或 calc_agent",
    "args": {{}},
    "status": "pending"
  }}
]
- 返回新列表就会直接覆盖旧任务列表（覆写）
- 全部完成返回空数组 []
"""
    resp = llm.invoke(prompt)
    try:
        new_tasks  = json.loads(resp.content)
    except Exception:
        new_tasks = []
    return {"tasks": new_tasks, "current_task": None}

# ---------------------- 任务分发节点：取出下一个 pending 任务 ----------------------
def pick_next_task(state: State) -> Dict[str, Any]:
    for t in state["tasks"]:
        if t.get("status") == "pending":
            return {"current_task": t}
    return {"current_task": None}

# ---------------------- 子 Agent 执行节点 ----------------------
def run_sub_agent(state: State) -> Dict[str, Any]:
    task = state["current_task"]
    if not task:
        return {}
    agent_name = task["agent_name"]
    if agent_name not in sub_agents:
        return {}

    sub_agent = sub_agents[agent_name]
    query = f"执行任务：{task['task_name']}，参数：{task['args']}"
    sub_result = sub_agent.invoke({"messages": [("user", query)]})

    # 更新任务状态
    updated_tasks = []
    for t in state["tasks"]:
        if t["task_id"] == task["task_id"]:
            t["status"] = "done"
            t["output"] = sub_result["messages"][-1].content
        updated_tasks.append(t)

    # 追加到汇总
    summary = state["result_summary"] + f"\n任务 {task['task_id']} 结果：{sub_result['messages'][-1].content}"
    return {"tasks": updated_tasks, "result_summary": summary}

# ---------------------- 条件路由 ----------------------
def route_after_pick(state: State):
    if state["current_task"] is None:
        # 没有待执行任务，回到规划器，看是否新增/修改任务
        return "planner"
    return "exec_sub"

def route_after_planner(state: State):
    if not state["tasks"]:
        return END
    return "pick_task"

# ---------------------- 构建图 ----------------------
builder = StateGraph(State)
builder.add_node("planner", main_planner)
builder.add_node("pick_task", pick_next_task)
builder.add_node("exec_sub", run_sub_agent)

builder.add_edge(START, "planner")
builder.add_conditional_edges("planner", route_after_planner, {"pick_task": "pick_task", END: END})
builder.add_conditional_edges("pick_task", route_after_pick, {"exec_sub": "exec_sub", "planner": "planner"})
builder.add_edge("exec_sub", "pick_task")

graph = builder.compile()

# ---------------------- 运行示例 ----------------------
if __name__ == "__main__":
    final = graph.invoke({
        "user_goal": "帮我查成都天气，并且计算 12 + 34",
        "tasks": [],
        "current_task": None,
        "result_summary": ""
    })
    print("\n===== 最终汇总 =====")
    print(final["result_summary"])
