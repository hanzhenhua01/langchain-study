import sys
from pathlib import Path

# 把 src 加入路径, __file__是graph.py, parent是agent, parent.parent是src, 把src的绝对路径加入sys.path,
# 然后导入agent.xxx就会去src下面找agent
SRC = Path(__file__).resolve().parent.parent
print(SRC)
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from agent.utils.env_utils import QWen_API_KEY, QWen_Base_URL
from agent.tools.demo1 import calculate

llm = ChatOpenAI(
    model="qwen3-max",
    temperature=0.9,
    api_key=QWen_API_KEY,
    base_url=QWen_Base_URL,
)

# def get_weather(city: str) -> str:
#     """Get weather for a given city"""
#     return f'it is always sunny in {city}'


# 实际上在1.0版本的langgraph中已经废弃了create_react_agent
# 而用from langchain.agents import create_agent代替，这个在langchain中已经写过
# graph = create_react_agent(llm, tools=[get_weather], prompt="you are a helpful assistant")
graph = create_agent(llm, tools=[calculate])

# 可以直接这样使用graph.invoke()来调用，就不需要langgraph dev了，然后可以使用pycharm的agent插件观测执行路径
# 记得输入必须用input={}, 必须有messages这个key, 消息列表里面必须有role和content两个key
if __name__ == "__main__":
    res = graph.invoke(input={"messages": [{"role": "user", "content": "calculate 12 and 12"}]})
    print(res)
