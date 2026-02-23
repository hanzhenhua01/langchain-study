from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, FewShotChatMessagePromptTemplate, PromptTemplate
from langchain_openai import ChatOpenAI

from agent.utils.env_utils import QWen_Base_URL, QWen_API_KEY

llm = ChatOpenAI(
    model="qwen3-max",
    base_url=QWen_Base_URL,
    api_key=QWen_API_KEY,
    temperature=0.9
)


# 案例
examples = [
    {
        "input": "2 and 2",
        "output": "4"
    },
    {
        "input": "3 and 4",
        "output": "7"
    }
]

base_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}")   # 这里的input, output和examples里面的对应
])
print(base_prompt.invoke({"input": "4 and 4", "output": "7"}))
# messages=[HumanMessage(content='4 and 4', additional_kwargs={}, response_metadata={}), AIMessage(content='7', additional_kwargs={},
final_prompt = FewShotChatMessagePromptTemplate(
    examples=examples,
    example_prompt=base_prompt,
)
final_template1 = ChatPromptTemplate.from_messages(
    [
        ("system", "你是一个智能AI助手"),
        final_prompt,
        ("human", "{input}")
    ]
)
# chain1 = final_template1 | llm
# print(chain1.invoke({"input": "4 and 4"}))
'''
[
  {"role": "system", "content": "你是一个..."},
  {"role": "user", "content": "2 and 2"},
  {"role": "assistant", "content": "4"},
  {"role": "user", "content": "3 and 4"},
  {"role": "assistant", "content": "7"},
  {"role": "user", "content": "4 and 4"}  // ← 来自 {input}
]
'''

final_template2 = ChatPromptTemplate.from_messages(
    [
        ("system", "你是一个智能AI助手"),
        final_prompt,
        MessagesPlaceholder(variable_name="input")
    ]
)
# chain2 = final_template2 | llm
# print(chain2.invoke({"input": [HumanMessage(content="4 and 4")]}))  # 这个HumanMessage要传入数组，上面变量占位符的时候可以传字符串

prompt = (
    PromptTemplate.from_template("帮我生成一个简短的，关于{topic}的报幕词")
    + "要求： 1.内容搞笑一点."
    + "2.使用{language}输出"
)
chain3 = prompt | llm
print(chain3.invoke({"topic": "相声", "language": "english"}))
