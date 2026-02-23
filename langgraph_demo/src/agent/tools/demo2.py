from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from pydantic import BaseModel, Field, create_model

from agent.utils.env_utils import QWen_API_KEY, QWen_Base_URL


llm = ChatOpenAI(
    model="qwen3-max",
    temperature=0.9,
    api_key=QWen_API_KEY,
    base_url=QWen_Base_URL,
)

# 除了用装饰器定义工具之外还可使用Runnable对象来作为一个工具，Runnable.as_tool()
# chain等都可以作为一个Runnable对象

prompt = PromptTemplate.from_template(
    "帮我生成一个简短的，关于{topic}的报幕词，要求使用{language}语言"
)

class Args(BaseModel):
    topic: str = Field(description="主题"),
    language: str = Field(description="语言")


chain = prompt | llm | StrOutputParser()
tool = chain.as_tool(
    name="报幕词generate工具",
    description="用来生成给定topic, 给定语言的报幕词",
    args_schema=create_model(
        "Args",
        topic=(str, Field(description="主题")),
        language=(str, Field(description="语言"))
    )
)
# as_tool起到的作用应该就是把chain.invoke()做一些包装,变成函数调用
# chain.invoke(
#     input={"topic": "相声", "language": "英文"}
# )
# 这里是套娃了, 但如果多个Runnable对象都作为工具的话, 那就应该这么使用
graph = create_agent(llm, tools=[tool])
res = graph.invoke(
    input={
        "messages":
            [
                {
                    "role": "user",
                    "content": "请帮我用英文生成相声的报幕词，搞笑一点的"
                }
            ]
    }
)
print(res)

# 它这还挺神奇的，都是invoke , 如果是RunnableLambda，直接invoke函数参数就行，PromptTemplate就需要invoke prompt的字典，不能少key, graph直接固定了，messages, role, content少一个都不行
# 记住RunnableLambda的invoke参数是完全自由的，函数定义什么参数，它就是什么参数
# PromptTemplate的invoke参数必须是input=dict(), dict的key必须包含prompt模板中定义的所有key, 否则会报错
# graph.invoke()的参数则是固定的，必须input=State的字典 它其实是看你的State状态定义了什么，如果没有自定义，那就是默认的State, 有messages字段，就需要传入input={"messages": [BaseMessage]}
# llm.invoke要求是字符串，BaseMessage列表，PromptValue(提示词模板的from_template返回值)