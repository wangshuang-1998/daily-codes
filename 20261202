from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from typing import TypedDict, Sequence
from langchain_core.messages import HumanMessage


# -------------------------- 模型配置 --------------------------
model = ChatOpenAI(
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    api_key="sk-cjbkfcvpauuqohxbaawmmohrfrskjwixzeqxowgsryidtwon",
    base_url="https://api.siliconflow.cn/v1",
    temperature=1.2,
    top_p=0.9,
    extra_body={"enable_thinking": False}
)

# -------------------------- 工具定义 --------------------------
class GetWeatherInput(BaseModel):
    city: str = Field(description="城市名称")

class AddInput(BaseModel):
    a: int = Field(description="第一个数")
    b: int = Field(description="第二个数")

@tool(args_schema=GetWeatherInput)
def get_weather(city: str) -> str:
    """获取城市天气"""
    return f"The weather in {city} is sunny."

@tool(args_schema=AddInput)
def add(a: int, b: int) -> int:
    """两个数字相加"""
    return a + b

tools = [get_weather, add]
llm_with_tools = model.bind_tools(tools)


# -------------------------- State --------------------------
class State(TypedDict):
    messages: Sequence[HumanMessage]


# -------------------------- 节点：LLM思考节点 --------------------------
def agent_node(state: State):
    resp = llm_with_tools.invoke(state["messages"])
    return {"messages": [resp]}


# -------------------------- 构建图 --------------------------
graph = StateGraph(State)
graph.add_node("agent", agent_node)
graph.add_node("tools", ToolNode(tools))

graph.add_edge(START, "agent")
graph.add_conditional_edges(
    source="agent",
    path=tools_condition
)
graph.add_edge("tools", "agent")

compiled_graph = graph.compile()


# -------------------------- 交互入口：循环接收用户输入 --------------------------
if __name__ == "__main__":
    print("=== 工具循环Agent（输入 exit 退出）===")
    messages = []
    while True:
        user_input = input("\n用户：")
        if user_input.strip().lower() == "exit":
            print("退出程序")
            break

        messages.append(HumanMessage(content=user_input))
        res = compiled_graph.invoke({"messages": messages})

        # 打印最新AI回复，并且更新历史消息，保持多轮上下文
        last_msg = res["messages"][-1]
        print(f"AI：{last_msg.content}")
        messages = res["messages"]
