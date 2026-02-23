from langchain.agents import create_agent

from agent.llm.llm import get_llm
from agent.tools.search_tool import web_search1
from agent.tools.search_tool2 import WebSearchTool


llm = get_llm(model="qwen3-max")
agent = create_agent(
    model=llm,
    tools=[WebSearchTool],
    system_prompt='你是一个智能体助手，请尽可能回答用户问题'
)

