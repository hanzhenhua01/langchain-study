# 开发一个只能雄安秘书，可以查询火车票，生成分析图标，获取网络上的数据
import asyncio
import httpx
from typing import List, Dict, Any
from contextlib import asynccontextmanager

from langchain_core.messages import ToolMessage, AIMessage, ToolCall, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import END, START
from langgraph.graph import MessagesState, StateGraph
from langchain_openai import ChatOpenAI
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import Field, create_model

from agent.utils.env_utils import Search_base_url, Metaso_API_KEY, QWen_Base_URL, QWen_API_KEY


llm = ChatOpenAI(
    model="qwen3-max",
    temperature=0.9,
    api_key=QWen_API_KEY,
    base_url=QWen_Base_URL,
)


@asynccontextmanager
async def http_client(headers: dict, verify: bool = False, timeout: int = 60):
    async with httpx.AsyncClient(headers=headers, timeout=timeout, verify=verify) as client:
        yield client


@tool("search_tool",
      description="搜索互联网上公开内容",
      args_schema=create_model("ToolArgSchema", query=(str, Field(..., description="搜索内容"))))
async def do_search(query: str) -> List[Dict[str, Any]]:
    headers = {
        'Authorization': f'Bearer {Metaso_API_KEY}',  # headers带上官网上拿的api-key
        'Accept': 'application/json',
        'Content-Type': 'application/json'
    }

    payload = {
        "q": query,
        "scope": "webpage",
        "includeSummary": False,
        "size": "5",
        "includeRawContent": False,
        "conciseSnippet": False
    }
    async with http_client(headers=headers) as client:
        resp = await client.post(Search_base_url, json=payload)
        return resp.json()['webpages']


class State(MessagesState):
    pass


class Workflow:
    def __init__(self):
        self.tools = []
        self.graph: CompiledStateGraph | None = None

    async def get_tools(self) -> None:
        self.tools += [do_search]

    async def agent_node(self, state: State) -> dict[str, list[AIMessage]]:
        if not self.tools:
            await self.get_tools()
        llm_with_tools = llm.bind_tools(self.tools)
        ai_message = await llm_with_tools.ainvoke(state["messages"])
        return {"messages": [ai_message]}

    async def build_graph(self) -> CompiledStateGraph:
        graph = StateGraph(State)
        graph.add_node("agent", self.agent_node)
        await self.get_tools()
        tool_node = ToolNode(self.tools)
        graph.add_node("tools", tool_node)
        graph.add_edge(START, "agent")
        # 如果是使用langgraph自定义的ToolNode，这里条件边，可以直接田间tool_condition函数，它会自动返回"tools"和"__end__"两种结果
        # 它默认工具节点只能叫"tools", 所以graph.add_node的时候一定要叫"tools"
        graph.add_conditional_edges("agent", tools_condition)
        graph.add_edge("tools", "agent")
        # 要使用interrupt_before, interrupt_after必须传入checkpointer
        # interrupt_before和interrupt_after也是在build节点传入
        complied_graph = graph.compile(checkpointer=MemorySaver(), interrupt_before=['tools'])
        return complied_graph

    def is_in_interrupt(self, config: RunnableConfig) -> bool:
        # 使用get_state判断是否在中断中, 需要传入config根据thread_id判断
        # next会记录下一个要运行的节点，如果非空说明在中断中
        if not self.graph:
            return False
        current_state = self.graph.get_state(config)
        return True if current_state.next else False

    async def human_action(self, config: RunnableConfig, result: str):
        state = await self.graph.aget_state(config)
        ai_message: AIMessage = state["messages"][-1]
        tool_call_info = ai_message.tool_calls[0]
        tool_call_result = f"用户打断了{tool_call_info['name']}的执行，并返回结果：{result}"
        tool_message = ToolMessage(tool_call_info["id"], content=tool_call_result)
        ai_message = AIMessage(content=tool_call_result)
        # 使用graph.update_state直接更新state, 在messages中加入一条tool_message和一条ai_message
        self.graph.update_state(config, values={"messages": [tool_message, ai_message]})

    async def __call__(self, state: dict | None, config: RunnableConfig):
        if not self.graph:
            self.graph = await self.build_graph()
        return await self.graph.ainvoke(input=state, config=config)


async def main():
    workflow = Workflow()
    config = {"configurable": {"thread_id": "111"}}
    # 需要用户输入，所以是个循环
    while True:
        # 工作流的输入是个state字典，state默认只定义了messages, 所以这里只需要传入messages
        # 如果处于中断中，且用户输入了y, 就继续执行，但这里的input输入一定要为None
        if workflow.is_in_interrupt(config=config):
            user_input = input("请输入回复，y or answer：")
            if user_input.strip() == 'y':
                result = await workflow(None, config=config)
                print(result["messages"][-1].content)
            else:  # 如果不是y则手动制造回复
                await workflow.human_action(config, user_input)
                return
        # 不是interrupt, 则判断应该是第一轮输入，则直接正常传参并执行；
        else:
            user_input = input("请输入回复，y or answer：")
            if user_input.strip() == 'break':
                break
            result = await workflow({"messages": [HumanMessage(content=user_input)]}, config=config)
            print(result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
