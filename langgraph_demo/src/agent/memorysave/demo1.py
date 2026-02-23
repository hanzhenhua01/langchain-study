# 记忆化存储
# 存储智能体和工作流中所有的上下文记录
# 短期存储：使agent能够跟踪多轮对话，也叫线程级别存储(会话级存储)
# 1.必须在创建代理时提供checkpointer, checkpointer可以实现代理状态的持久性
# 2.在运行代理时配置中提供thread_id, thread_id是会话的唯一标识符
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph

from agent.utils.env_utils import QWen_API_KEY, QWen_Base_URL
from agent.tools.demo3 import SearchDemo


llm = ChatOpenAI(
    model="qwen3-max",
    temperature=0.9,
    api_key=QWen_API_KEY,
    base_url=QWen_Base_URL,
)

# mysql+pymysql://root:123456@localhost:3306/test
checkpointer = InMemorySaver()  # 短期记忆保存到内存中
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
    input={"messages": [HumanMessage(content="那长沙呢")]},
    config=config,
)
print(resp2["messages"][-1].content)