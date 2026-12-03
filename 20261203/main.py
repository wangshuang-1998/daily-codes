from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from operator import add
from langgraph.graph.message import add_messages, AnyMessage


# ====================== 子Agent1 State与图 ======================
class SubStateA(TypedDict):
    foo: Annotated[list[int], add]

def subA_node1(state: SubStateA) -> SubStateA:
    return {"foo": [state["foo"][-1] + 1]}

def subA_node2(state: SubStateA) -> SubStateA:
    return {"foo": [state["foo"][-1] + 2]}

subA_graph = StateGraph(SubStateA)
subA_graph.add_node("subA_n1", subA_node1)
subA_graph.add_node("subA_n2", subA_node2)
subA_graph.add_edge(START, "subA_n1")
subA_graph.add_edge("subA_n1", "subA_n2")
subA_graph.add_edge("subA_n2", END)
sub_agent1 = subA_graph.compile()


# ====================== 子Agent2 State与图 ======================
class SubStateB(TypedDict):
    foo: Annotated[list[int], add]

def subB_node1(state: SubStateB) -> SubStateB:
    return {"foo": [state["foo"][-1] + 10]}

def subB_node2(state: SubStateB) -> SubStateB:
    return {"foo": [state["foo"][-1] + 20]}

subB_graph = StateGraph(SubStateB)
subB_graph.add_node("subB_n1", subB_node1)
subB_graph.add_node("subB_n2", subB_node2)
subB_graph.add_edge(START, "subB_n1")
subB_graph.add_edge("subB_n1", "subB_n2")
subB_graph.add_edge("subB_n2", END)
sub_agent2 = subB_graph.compile()


# ====================== 子Agent3 State与图 ======================
class SubStateC(TypedDict):
    foo: Annotated[list[int], add]

def subC_node1(state: SubStateC) -> SubStateC:
    return {"foo": [state["foo"][-1] + 100]}

def subC_node2(state: SubStateC) -> SubStateC:
    return {"foo": [state["foo"][-1] + 200]}

subC_graph = StateGraph(SubStateC)
subC_graph.add_node("subC_n1", subC_node1)
subC_graph.add_node("subC_n2", subC_node2)
subC_graph.add_edge(START, "subC_n1")
subC_graph.add_edge("subC_n1", "subC_n2")
subC_graph.add_edge("subC_n2", END)
sub_agent3 = subC_graph.compile()


# ====================== 主图 State ======================
class State(TypedDict):
    foo: Annotated[list[int], add]
    messages: Annotated[list[AnyMessage], add_messages]


def node_main1(state: State) -> State:
    return {"foo": [state["foo"][-1] + 5]}

def node_main3(state: State) -> State:
    return {"foo": [state["foo"][-1] + 7]}


# 构建主图
main_graph = StateGraph(State)
main_graph.add_node("node_main1", node_main1)
main_graph.add_node("sub_agent1", sub_agent1)
main_graph.add_node("sub_agent2", sub_agent2)
main_graph.add_node("sub_agent3", sub_agent3)
main_graph.add_node("node_main3", node_main3)

# 主图流程：node_main1 之后 3个子Agent并行，全部完成后到 node_main3
main_graph.add_edge(START, "node_main1")
main_graph.add_edge("node_main1", "sub_agent1")
main_graph.add_edge("node_main1", "sub_agent2")
main_graph.add_edge("node_main1", "sub_agent3")

main_graph.add_edge("sub_agent1", "node_main3")
main_graph.add_edge("sub_agent2", "node_main3")
main_graph.add_edge("sub_agent3", "node_main3")

main_graph.add_edge("node_main3", END)

main_graph_compiled = main_graph.compile()

# 画图
main_graph_compiled.get_graph().draw_mermaid_png(output_file_path="./multi_sub_agent.png")

# 执行
result = main_graph_compiled.invoke({"foo": [1]})
print(result)
