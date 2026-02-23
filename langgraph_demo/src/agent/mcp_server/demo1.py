import asyncio
import threading
import time

from fastmcp import FastMCP
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI

from agent.utils.env_utils import QWen_API_KEY, QWen_Base_URL
server = FastMCP(name="mymcp")

llm = ChatOpenAI(
    model="qwen3-max",
    temperature=0.9,
    api_key=QWen_API_KEY,
    base_url=QWen_Base_URL,
)


@server.tool("get greeting for user")
def say_hello_to_user(name: str) -> str:
    return f'hello, {name}, i am ai assistant'


@server.prompt
def ask_about_topic(topic: str) -> str:
    return f'能否给我解释一下{topic}这个概念？'


mcp_server_config = { # 这里直接使用地址即可，外网的mcp服务也一样
    "mymcp": {"url": "http://localhost:8080/sse", "transport": "sse"}  # 必须是server_name: {url, transport}对应的，否则找不到server_name会报错
}


mcp_client = MultiServerMCPClient(connections=mcp_server_config)
async def create_mcp_agent():
    mcp_tools = await mcp_client.get_tools(server_name="mymcp") # 这个name要和mcp_server_config中的一致，和server中的也要一致，server中的tool name是以server_name + '_' + 'tool_name'的
    prompt = await mcp_client.get_prompt("mymcp", "ask_about_topic", arguments={"topic": "机器学习"})
    print(prompt)
    agent = create_agent(llm, tools=mcp_tools)
    return agent


def run_server():
    server.run(transport="sse", port=8080)
    server.run(transport="streamable-http", port=8081)


async def main():
    ag = await create_mcp_agent()
    # mcp tools 都是异步工具，所以这里调用必须使用ainvoke
    res = await ag.ainvoke({"messages": [HumanMessage(content="用户名字是hzh, 调用get greeting for user这个工具生成问候语句")]})
    print(res["messages"][-1].content)


if __name__ == '__main__':
    threading.Thread(target=run_server).start()
    time.sleep(1)
    asyncio.run(main())

