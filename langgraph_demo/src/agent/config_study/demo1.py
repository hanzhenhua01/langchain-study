from typing import List
from langchain.agents import AgentState, create_agent
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langchain.messages import AnyMessage
from agent.utils.env_utils import QWen_API_KEY, QWen_Base_URL


llm = ChatOpenAI(
    model="qwen3-max",
    temperature=0.9,
    api_key=QWen_API_KEY,
    base_url=QWen_Base_URL,
)

def prompt(state: AgentState, config: RunnableConfig) -> List[AnyMessage]:
    user_name = config["configurable"]["user_name"]
    system_prompt = f"你是一个智能助手，当前用户的名字是:{user_name}"
    return [SystemMessage(content=system_prompt)] + state["messages"]
    # 也可以return [{'role': 'system', "content": system_prompt}]，但这样pycharm会标黄


# 这个参数是config: RunnableConfig, 它不需要加在args_schema中，也不需要大模型传参
# 如果有config和其他参数混合，config必须写在最后一个，而且不能写在args_schema中，比如query: str, config: RunnableConfig
@tool("get_user_name", description="get current_user_name")
def get_user_name(config: RunnableConfig) -> dict[str, str]:
    print("用户名为", config["configurable"]["user_name"])
    return {"username": config["configurable"]["user_name"]}


agent = create_agent(llm, tools=[get_user_name])
resp = agent.invoke(input={"messages": [{"role": "user", "content": "请获取当前用户的名字"}]}, config={"configurable": {"user_name": "张三封"}})
print(resp)