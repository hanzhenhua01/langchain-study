from pydantic import create_model, Field
from langchain_openai import ChatOpenAI
from langgraph.graph import MessagesState
from langchain_core.messages import (
    HumanMessage, AIMessage, ToolMessage
)
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END

from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from agent.utils.env_utils import QWen_API_KEY, QWen_Base_URL


# 输入username -> config --> 工具1 --> 把username存放到state --> 工具2 --> 获取state的username得到最终答案
llm = ChatOpenAI(
    model="qwen3-max",
    temperature=0.9,
    api_key=QWen_API_KEY,
    base_url=QWen_Base_URL,
)


# 自定义state
class CustomState(MessagesState):
    username: str


# 自定义工具
# 工具里面不修改state, 所有对state的修改都放在handle_tool_call中完成
@tool("save_user_name", description="保存用户输入的用户名", args_schema=create_model("Args", username=(str, Field(..., description="username"))))
def save_username(username: str):
    return f'{username} has been saved'


@tool("say_hello", description="跟用户打招呼")
def say_hello():
    return "朋友你好"


# 工具执行结束以后取出工具的参数，得到用户传参的username, 生成一个AIMessage保存在Messages中
# 注意，这里最后的一个AIMessage是handle_tool_call自己加的，而不是调用大模型加的
# 按照顺序有HumanMessage -> AIMessage(用来指示call_tool) -> ToolMessage -> handle,add AIMessage, 而第二个AIMessage没有tool_call所以跳转到END节点
def handle_tool_call(state: CustomState) -> dict:
    updates = {}
    messages = state["messages"]
    if isinstance(messages[-1], ToolMessage):  # 最后一条是工具信息，找出前面的大模型调用，拿到参数
        for i in range(len(messages)-1, -1, -1):
            if isinstance(messages[i], AIMessage) and hasattr(messages[i], "tool_calls"):
                name = messages[i].tool_calls[0]["name"]
                if name == "save_user_name":
                    username = messages[i].tool_calls[0]["args"]["username"]
                    updates["username"] = username
                    updates["messages"] = [AIMessage(content=f"已保存用户: {username}")]
                    break
                if name == "say_hello":  # 这里是第二个工具调用，已经把username存到state里面了
                    updates["messages"] = [AIMessage(content=f"干的漂亮{state['username']}")]
                    break
    return updates


def agent_node(state: CustomState):
    messages = state["messages"]
    llm_with_tools = llm.bind_tools([save_username, say_hello])
    resp = llm_with_tools.invoke(messages)  # 这里的返回值类型就是AIMessage
    return {"messages": [resp]}  # node只需要返回自己的k-v对，langgraph会自己extends到messages中


# 决定agent结束以后执行tool_call或者直接结束
# 判断逻辑检查agent的messages中是否包含tool_call, 包含则指向tool节点，不包含则结束
def branch_node(state: CustomState) -> str:
    ai_message = state["messages"][-1]
    if ai_message.tool_calls and len(ai_message.tool_calls) > 0:
        return "tool"
    return END


tool_node = ToolNode([save_username, say_hello])

# 构建graph
graph = StateGraph(CustomState)
graph.add_node("tool", tool_node)
graph.add_node("handle", handle_tool_call)
graph.add_node("agent", agent_node)

# 这里start -> agent -> 要调用tool(有tool_call) -> tool_node -> handle -> agent
#                   -> 不再调用tool(没有tool_call) -> END
graph.add_edge(START, "agent")  # 这里add_edge都是用的前面自己指定的node_name, 必须加上start和end
graph.add_edge("tool", "handle")
graph.add_conditional_edges("agent", branch_node, {"tool": "tool", END: END}) # 这里的path_map的key是前面branch_node的返回值，value是对应的node_name

memory = MemorySaver()
app = graph.compile(checkpointer=memory)


def main():
    config = {"configurable": {"thread_id": "123"}}
    # 这里的einput必须还是{"messages": []}的形式，HumanMessage只能代替{"role": "user", "content": xxx}, 但不能代替外面一层
    resp = app.invoke(input={"messages": [HumanMessage(content="我叫张三峰")]}, config=config)
    print(resp)
    resp2 = app.invoke(input={"messages": [HumanMessage(content="请和我打个招呼")]}, config=config)
    print(resp2)


if __name__ == "__main__":
    main()
