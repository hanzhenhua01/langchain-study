# 使用llm.with_structed_output(Type(BaseModel))来传入一个Pydantic实例，格式化大模型的输出

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import SimpleJsonOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.rate_limiters import InMemoryRateLimiter
from pydantic import BaseModel, Field
from typing import List

from agent.llm.llm import get_llm

llm = get_llm(model="qwen3-max", temperature=0.9, rate_limiter=InMemoryRateLimiter(requests_per_second=10))

class Movie(BaseModel):
    name: str = Field(description="电影名称")
    year: str = Field(description="电影上映年份")
    director: str = Field(description="导演")
    person: List[str] = Field(description="主演")

# 给llm调用with_structured_output, 并传入一个Pydantic子类，格式化大模型的输出
def test1():
    structured_llm = llm.with_structured_output(Movie)

    template = ChatPromptTemplate.from_messages(
        [
            ("system", "你是一个智能AI助手，对各种电影非常了解"),
            ("human", "请提供电影<<{movie_name}>>的相关信息")
        ]
    )
    chain = template | structured_llm
    resp = chain.invoke({"movie_name": "功夫之王"})
    print(resp)  # 直接输出的是Movie对象，可以做各种Pydantic操作，比如model_dump(), model_dump_json()等

# 另一种格式化输出方式是使用langchain自带的SimpleJsonOutputParser
def test2():
    template = ChatPromptTemplate.from_messages(
        [
            ("system", "你是一个智能AI助手，对各种电影非常了解"),
            MessagesPlaceholder(variable_name="human_msg")
        ]
    )
    chain = template | llm | SimpleJsonOutputParser()  # 直接使用SimpleJsonOutputParser()
    content = """
    请提供电影<<功夫之王>>的相关信息, 结果必须是一个Json, 
    包含三个key, 分别是year: 上映时间，director: 导演，person: 主演，可以是列表
    """
    resp = chain.invoke({"human_msg": [HumanMessage(content=content)]})
    print(resp)


# test1()
# test2()
