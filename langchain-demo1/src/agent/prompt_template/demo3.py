# 用户消息提示词
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from agent.utils.env_utils import QWen_Base_URL, QWen_API_KEY

llm = ChatOpenAI(
    model="qwen3-max",
    base_url=QWen_Base_URL,
    api_key=QWen_API_KEY,
    temperature=0.9
)

# {topic}是变量占位符
prompt_template1 = ChatPromptTemplate.from_messages([
    ("system", "你是一个幽默的电视台主持人"),
    ("user", "请帮我生成一个简短的，关于{topic}的报幕词")
])

# resp = prompt_template1.invoke({"topic": "相声"})
# print(resp)

# chain = prompt_template1 | llm
# resp = chain.invoke({"topic": "相声"})
# print(resp)

# 消息占位符
prompt_template2 = ChatPromptTemplate.from_messages(
    [
        ("system", "你是一个幽默的电视台主持人"),
        MessagesPlaceholder(variable_name="input"),  # 这一行就是一个占位符，占位符的名字就叫input, 后面传参的时候传入invoke即可
    ]
)
resp = prompt_template2.invoke({"input": [HumanMessage(content="请帮我生成一个简短的，关于相声的报幕词")]})  # 传入参数input=HumanMessage, 就是一条用户输入消息
print(resp)

chain = prompt_template2 | llm
print(chain.invoke({"input": [HumanMessage(content="请帮我生成一个简短的，关于相声的报幕词")]}))
