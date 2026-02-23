# 记忆化存储
# 使用sqlite做长期存储
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver

from agent.utils.env_utils import QWen_API_KEY, QWen_Base_URL
from agent.tools.demo3 import SearchDemo


llm = ChatOpenAI(
    model="qwen3-max",
    temperature=0.9,
    api_key=QWen_API_KEY,
    base_url=QWen_Base_URL,
)


with SqliteSaver.from_conn_string("./checkpoint.db") as checkpointer: # 短期记忆保存到内存中
    checkpointer.setup()  # 首次使用的时候要加上checkpointer.setup()建表， 第二次就可以不用了，会重新建表
    graph = create_agent(llm, tools=[SearchDemo()], checkpointer=checkpointer)
    # 只有用StateGraph自定义的graph, 才能调用compile函数并传入checkpointer, create_agent创建的graph没有compile方法
    # graph = StateGraph()
    # graph.compile(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": "123"}}
    resp = graph.invoke(
        input={"messages": [HumanMessage(content="今天北京天气如何")]},
        config=config
    )
    print(resp["messages"][-1].content)
    resp2 = graph.invoke(
        input={"messages": [HumanMessage(content="那南京呢")]},
        config=config,
    )
    print(resp2["messages"][-1].content)

    # 使用graph.get_state获取当前会话的所有历史记录；传入对应的config即thread_id
    resp = graph.get_state(config={"configurable": {"thread_id": "123"}})
    print(resp)