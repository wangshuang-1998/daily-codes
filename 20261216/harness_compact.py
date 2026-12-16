"""用 LangChain 的 agent harness（`create_agent`）实现上下文压缩。

这里的 "harness" 指 `create_agent` 搭出来的 "模型 <-> 工具" 循环骨架：
压缩不需要改模型、也不用改工具，而是通过给它挂 middleware 完成。
middleware 的 `before_model` 会在每一轮模型调用前看到当前 messages，
返回 `RemoveMessage` / 替换后的消息即可缩小持久化的历史。

两种做法，本文件都给了可运行的实现：

1) 内置中间件（推荐，生产路径）
   - `ContextEditingMiddleware` + `ClearToolUsesEdit`
     最省钱：不调用模型，只把"旧的工具结果"清成占位符。
   - `SummarizationMiddleware`
     仍有超限时，用模型把更早的历史压成结构化摘要（对齐 s08 的 compact_history）。

2) 自定义中间件（`SlidingWindowMiddleware`）
   纯截断的滑动窗口，零模型调用，用来理解 middleware 到底怎么接进 harness。

运行：
    uv run python MCP/harness_compact.py            # 默认内置压缩
    uv run python MCP/harness_compact.py --mode custom
"""

from __future__ import annotations

import argparse
import asyncio

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ClearToolUsesEdit,
    ContextEditingMiddleware,
    SummarizationMiddleware,
)
from langchain_core.messages import RemoveMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

MODEL = "qwen3.5:4b"
BASE_URL = "http://localhost:11434"

# 触发阈值。真实项目按模型上下文窗口的 ~70% 设，这里调小方便观察。
TOKEN_LIMIT = 8_000


# --------------------------------------------------------------------- 工具

@tool
def add(a: int, b: int) -> int:
    """两数相加。"""
    return a + b


@tool
def repeat(text: str, times: int = 1) -> str:
    """把 text 重复 times 次；用来制造"大工具结果"观察压缩效果。"""
    return text * times


def make_tools():
    return [add, repeat]


# ------------------------------------------------------- 2) 自定义中间件示例

class SlidingWindowMiddleware(AgentMiddleware):
    """最简压缩：超过阈值就丢掉早期消息，只保证最近 N 条。

    - 纯截断，零模型调用，最便宜、最可预测；
    - 切点不能落在 ToolMessage 上，否则 tool_result 会和它的 tool_call 分离，
      模型下一轮会因为 "tool_call 没有对应 result" 报错。
    """

    def __init__(self, max_tokens: int = TOKEN_LIMIT, keep_messages: int = 10) -> None:
        super().__init__()
        self.max_tokens = max_tokens
        self.keep_messages = keep_messages

    def before_model(self, state, runtime):
        messages = list(state["messages"])
        if count_tokens_approximately(messages) <= self.max_tokens:
            return None

        cut = max(0, len(messages) - self.keep_messages)
        # 让切点尽可能落在完整的 tool 调用之后
        while cut > 0 and isinstance(messages[cut], ToolMessage):
            cut -= 1
        if cut <= 0:
            return None

        dropped = messages[:cut]
        # 关键：持久化裁剪必须显式发 RemoveMessage，不能只改"这次调用看到的视图"
        return {"messages": [RemoveMessage(id=m.id) for m in dropped]}


# ------------------------------------------------------------- 组装 harness

SYSTEM_PROMPT = (
    "You are a helpful assistant. Use the available tools when useful. "
    "Earlier messages may have been compacted by middleware."
)


def build_builtin_agent(llm):
    """挂内置压缩中间件：先清旧工具结果，再进行摘要。"""
    compression = [
        ContextEditingMiddleware(
            edits=[ClearToolUsesEdit(trigger=2_000, keep=3, clear_tool_inputs=True)],
        ),
        SummarizationMiddleware(
            model=llm,
            trigger=("tokens", TOKEN_LIMIT),
            keep=("messages", 6),
            trim_tokens_to_summarize=2_000,
        ),
    ]
    return create_agent(
        llm, make_tools(), middleware=compression, system_prompt=SYSTEM_PROMPT
    )


def build_custom_agent(llm):
    """只挂自定义滑动窗口中间件。"""
    return create_agent(
        llm,
        make_tools(),
        middleware=[SlidingWindowMiddleware()],
        system_prompt=SYSTEM_PROMPT,
    )


def build_agent(mode: str = "builtin", llm=None):
    llm = llm or ChatOllama(model=MODEL, base_url=BASE_URL)
    return build_builtin_agent(llm) if mode == "builtin" else build_custom_agent(llm)


# ------------------------------------------------------------------- 运行

async def demo(mode: str) -> None:
    agent = build_agent(mode)
    result = await agent.ainvoke(
        {"messages": [("human", "把 'abc' 重复 3 次，然后算 1+2 等于多少？")]}
    )
    for message in result["messages"]:
        message.pretty_print()


def main() -> int:
    parser = argparse.ArgumentParser(description="harness(create_agent) 上下文压缩 demo")
    parser.add_argument("--mode", choices=["builtin", "custom"], default="builtin")
    args = parser.parse_args()
    asyncio.run(demo(args.mode))
    return 0


# 接到现有 MCP agent（MCP/test2.py）上，只加一个 middleware 参数即可：
#
#     from langchain.agents import create_agent
#     from harness_compact import SlidingWindowMiddleware
#
#     tools = await client.get_tools()
#     agent = create_agent(llm, tools, middleware=[SlidingWindowMiddleware()])
#
# 想用内置方案就换成 build_builtin_agent 里那组 middleware。


if __name__ == "__main__":
    raise SystemExit(main())
