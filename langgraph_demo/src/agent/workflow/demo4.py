# 开发一个只能雄安秘书，可以查询火车票，生成分析图标，获取网络上的数据
import asyncio
import json
import httpx
from typing import List, Dict, Any
from contextlib import asynccontextmanager

from langchain_core.messages import ToolMessage, AIMessage, ToolCall, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import END, START
from langgraph.graph import MessagesState, StateGraph
from langchain_openai import ChatOpenAI
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt, StateSnapshot, Command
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


mcp_server_config = {
    "12306-mcp": {
        "transport": "streamable_http",
        "url": "https://mcp.api-inference.modelscope.net/bef30cb6cbd84d/mcp"
    }
}
mcp_client = MultiServerMCPClient(mcp_server_config)


# 自定义工具调用，加入工具节点
class BasicToolsNode:
    """异步工具调用，接受工具名称并建立名称索引；
    并发执行AIMessage中的工具调用(tool_calls列表中有多个工具调用)
    自动处理同步，异步适配"""
    def __init__(self, tools: list):
        self.tools: dict[str, BaseTool] = {_tool.name: _tool for _tool in tools}

    # 并发执行，可能有多个工具调用一起发过来，执行完成后一起返回
    async def __call__(self, state: dict) -> dict[str, List[ToolMessage]]:
        # 工具调用会存放在state["messages"]的AIMessage中
        # 大模型执行完之后就来到工具节点，这里AIMessage就取最后一条
        message = state["messages"][-1]
        if isinstance(message, AIMessage) and message.tool_calls and len(message.tool_calls) > 0:
            tool_call = message.tool_calls[0]
            if tool_call["name"] == "search_tool":
                # 第二种中断方式是用户手动在代码内interrupt()中断，它就得使用自定义类
                resp = interrupt(value="用户中断了该工具的执行，请选择y,或用户手动返回消息")
                if resp["human_command"] == 'y':
                    pass  # 继续执行该工具
                else:  # 用户手动返回工具结果
                    return {"messages": [ToolMessage(
                        tool_call_id=tool_call["id"],
                        content=resp["human_command"])]
                    }
            tool_messages = await self._execute_tool_calls(message.tool_calls)
            return {"messages": tool_messages} # 这里要使用默认的State定义的messages, 它的reducer是把messages列表id不同则追加，id相同则覆盖
        return {}

    async def _execute_tool_calls(self, tool_calls: List[ToolCall]) -> List[ToolMessage]:
        tasks = [self.execute_single_tool(tool_call) for tool_call in tool_calls]
        return await asyncio.gather(*tasks, return_exceptions=True)

    async def execute_single_tool(self, tool_call: ToolCall) -> ToolMessage:
        tool_ = self.tools[tool_call["name"]]
        try:
            if hasattr(tool_, "ainvoke"):
                tool_result = await tool_.ainvoke(tool_call["args"])
            else:
                tool_result = await asyncio.to_thread(tool_.invoke, tool_call["args"])
            return ToolMessage(tool_call_id=tool_call["id"], name=tool_call["name"], content=json.dumps(tool_result))
        except Exception as e:
            content = f"工具执行出错: {e}"
            return ToolMessage(tool_call_id=tool_call["id"], name=tool_call["name"], content=content)


class State(MessagesState):
    pass


class Workflow:
    def __init__(self):
        self.tools = []
        self.graph: CompiledStateGraph | None = None

    async def get_tools(self) -> None:
        # self.tools += await mcp_client.get_tools(server_name="12306-mcp")
        self.tools += [do_search]

    async def agent_node(self, state: State) -> dict[str, list[AIMessage]]:
        if not self.tools:
            await self.get_tools()
        llm_with_tools = llm.bind_tools(self.tools)
        ai_message = await llm_with_tools.ainvoke(state["messages"])
        return {"messages": [ai_message]}

    async def tool_node(self, state: dict) -> dict[str, list[ToolMessage]]:
        if not self.tools:
            await self.get_tools()
        # 节点就是一个接受state的函数，而BasicTool定义了__call__方法，可以直接进行函数调用obj(state), 所以可以直接作为一个节点使用
        tool_node = BasicToolsNode(self.tools)
        tool_message = await tool_node(state)
        return tool_message

    async def build_graph(self) -> CompiledStateGraph:
        graph = StateGraph(State)
        graph.add_node("agent", self.agent_node)
        graph.add_node("tool", self.tool_node)
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", self.condition_branch, {"tool": "tool", END: END})
        graph.add_edge("tool", "agent")
        complied_graph = graph.compile(checkpointer=MemorySaver())
        return complied_graph

    @staticmethod
    def condition_branch(state: dict) -> str:
        if not state["messages"]:
            raise ValueError("messages is empty")
        message = state["messages"][-1]
        if isinstance(message, AIMessage) and message.tool_calls and len(message.tool_calls) > 0:
            return "tool"
        return END

    def get_state(self, config: RunnableConfig) -> StateSnapshot | None:
        if not self.graph:
            return None
        return self.graph.get_state(config)

    def is_in_interrupt(self, config: RunnableConfig) -> bool:
        # 使用get_state判断是否在中断中, 需要传入config根据thread_id判断
        # next会记录下一个要运行的节点，如果非空说明在中断中
        current_state = self.get_state(config)
        if not current_state:
            return False
        return True if current_state.next else False

    async def __call__(self, state: dict | Command, config: RunnableConfig):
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
        if workflow.is_in_interrupt(config):
            current_state = workflow.get_state(config)
            user_input = input("请输入回复，y or answer：")
            value = current_state.interrupts[0].value
            print("interrupt: ", value)
            # 这里其实直接把Command种的resume参数传给了interrupt的返回值
            human_command = Command(resume={'human_command': user_input})
            result = await workflow(human_command, config=config)
            print(result["messages"][-1].content)
        # 不是interrupt, 则判断应该是第一轮输入，则直接正常传参并执行；
        else:
            user_input = input("请输入问题：")
            if user_input.strip() == 'break':
                break
            result = await workflow({"messages": [HumanMessage(content=user_input)]}, config=config)
            print(result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
