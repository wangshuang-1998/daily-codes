from langchain_mcp_adapters.client import MultiServerMCPClient
import asyncio
from langchain_ollama import ChatOllama
from langchain.agents import create_agent


llm = ChatOllama(model="qwen3.5:4b", base_url="http://localhost:11434")

mcp_server_config = {
    "mineru": {
        "transport": "sse",
        "url": "http://localhost:8001/sse",
    }
}

client = MultiServerMCPClient(mcp_server_config)


async def create_agent_test():
    tools = await client.get_tools()
    agent = create_agent(llm, tools)
    return agent


async def test_agent():
    agent = await create_agent_test()
    result = await agent.ainvoke(
        {
            "messages": [
                (
                    "human",
                    r"用 parse_document 工具解析 D:\project_3\20261215\test.pdf 的第1到5页，返回markdown结果",
                )
            ]
        }
    )
    print(result)


if __name__ == "__main__":
    asyncio.run(test_agent())
