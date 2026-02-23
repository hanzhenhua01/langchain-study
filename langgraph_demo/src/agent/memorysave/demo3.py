# 长期存储，跨会话的存储，使用get_store函数从数据库中获取历史记录
# 在create_agent中长期存储用store参数，短期存储用checkpointer参数
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph
from agent.utils.env_utils import QWen_API_KEY, QWen_Base_URL


llm = ChatOpenAI(
    model="qwen3-max",
    temperature=0.9,
    api_key=QWen_API_KEY,
    base_url=QWen_Base_URL,
)

with (SqliteSaver.from_conn_string("./checkpoint.db") as checkpointer,
      SqliteSaver.from_conn_string("./save.db") as store):
    checkpointer.setup()
    store.setup()
    graph = create_agent(llm, checkpointer=checkpointer, store=store)
    # 自定义StateGraph也可以在compile中传入checkpointer, store
    # graph = StateGraph()
    # graph.compile(checkpointer=checkpointer, store=store)
    config = {"configurable": {"thread_id": "123"}}
    resp1 = graph.invoke(
        input={"messages": [HumanMessage(content="给我一个关于相声的报幕词")]},
        config=config
    )
    print(resp1["messages"][-1].content)
    print('-------------------------------')
    resp2 = graph.invoke(
        input={"messages": [HumanMessage(content="给我关于流行歌曲《忐忑》的")]},
        config=config
    )
    print(resp2["messages"][-1].content)
    print('-------------------------')
    # 短期存储
    short = graph.get_state(config=config)
    # 长期存储
    long = graph.get_state_history(config=config)
    print(short)
    print('---------------------------')
    print(long)