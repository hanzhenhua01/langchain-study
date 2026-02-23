# 带认证的mcp server
import asyncio
import threading
import time
from fastmcp import FastMCP
from fastmcp.server.auth.providers.jwt import JWTVerifier, RSAKeyPair
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI

from agent.utils.env_utils import QWen_API_KEY, QWen_Base_URL

key_pair = RSAKeyPair.generate()

auth = JWTVerifier(
    public_key=key_pair.public_key,
    issuer="http://localhost",
    audience="hzh-dev",
)

llm = ChatOpenAI(
    model="qwen3-max",
    temperature=0.9,
    api_key=QWen_API_KEY,
    base_url=QWen_Base_URL,
)

server = FastMCP(name="authmcp", auth=auth)


@server.tool("get greeting for user")
def say_hello(username: str) -> str:
    return f'hello, {username}, i am ai assistant'


@server.prompt
def ask_about_topic(topic: str) -> str:
    return f'can you tell me about {topic}?'


# 注意，真实场景中mcp_config是客户端的，它调用不了这里的key_pair, 需要单独提供一个获取token的api, 然后客户端先获取token，再访问服务端
mcp_config = {
    "authmcp": {
        "url": "http://localhost:8080/sse",
        "transport": "sse",
        "headers": {
            'Authorization': f'Bearer {key_pair.create_token(subject="dev", issuer="http://localhost", audience="hzh-dev", expires_in_seconds=3600)}'
        }
    }
}

mcp_client = MultiServerMCPClient(connections=mcp_config)

async def create_mcp_agent():
    mcp_tool = await mcp_client.get_tools(server_name="authmcp")
    print(mcp_tool)
    prompt = await mcp_client.get_prompt("authmcp", "ask_about_topic", arguments={"topic": "machine learning"})
    print(prompt)
    agent = create_agent(llm, tools=mcp_tool)
    return agent


async def main():
    agent = await create_mcp_agent()
    res = await agent.ainvoke({"messages": [HumanMessage(content="你现在有哪些工具")]})
    print(res["messages"][-1].content)


def run_server():
    server.run(transport="sse", port=8080)


# 这里重启要把端口上面的进程杀死；要不然可能用第二次启动的token去验证第一次的公钥，然后401
if __name__ == "__main__":
    threading.Thread(target=run_server).start()
    time.sleep(1)
    asyncio.run(main())
