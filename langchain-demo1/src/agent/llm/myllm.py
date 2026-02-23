
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import SimpleJsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_deepseek import ChatDeepSeek
from pydantic import BaseModel, Field

from agent.llm.my_custom_llm import BaiLianCustomChatModel
from agent.utils.env_utils import DeepSeek_API_KEY, DeepSeek_Base_URL


# temperature 是一个生成参数，用于控制输出的随机性与创造性，越接近0，回答越保守，正确率高
# llm = ChatOpenAI(model="deepseek-v3.2-exp",
#                  temperature=1.3,
#                  api_key=DeepSeek_API_KEY,
#                  base_url=DeepSeek_Base_URL)

rate_limiter = InMemoryRateLimiter(
    requests_per_second=0.1,  # 每秒0.1个请求，即10s一个请求
    check_every_n_seconds=0.1, # 每0.1秒检查一下是否能发请求
    max_bucket_size=10,    # 最大的并发请求数
)

llm = ChatDeepSeek(api_key=DeepSeek_API_KEY,
                    api_base=DeepSeek_Base_URL,   # chatdeepseek里面是api_base, chatopenai里面是base_url, 参数名不一样
                    model="deepseek-v3.2",
                    temperature=1.3,
                    rate_limiter=rate_limiter)

llm2 = BaiLianCustomChatModel(api_key=DeepSeek_API_KEY,
                    base_url=DeepSeek_Base_URL,   # chatdeepseek里面是api_base, chatopenai里面是base_url, 参数名不一样
                    model="deepseek-v3.2-exp",
                    temperature=1.3)

# resp = llm.invoke(input="你好")
# print(type(resp))  #<class 'langchain_core.messages.ai.AIMessage'>， 说明是AI生成的，tool生成的是ToolMessage
# print(resp)

# for chunk in llm.stream(input="你好"):  # 一个token一个token输出的，可能是一个词，也可能是个字或标点符号
#     print(chunk.text)


model = init_chat_model(   #langchain v1.0之后出现的写法
    # model="deepseek-v3.2",
    model="qwen3-max",
    model_provider='openai',
    api_key=DeepSeek_API_KEY,
    base_url=DeepSeek_Base_URL,
    temperature=1.3,
    rate_limiter=rate_limiter,
)
# resp = model.invoke(input="你好")
# print(resp)


class Movie(BaseModel):
    title: str = Field(..., description="电影名称")
    year: str = Field(..., description="电影上映年份")
    director: str = Field(..., description="导演")
    rating: float = Field(..., description="评分")

llm3 = ChatDeepSeek(api_key=DeepSeek_API_KEY,
                    api_base=DeepSeek_Base_URL,   # chatdeepseek里面是api_base, chatopenai里面是base_url, 参数名不一样
                    model="deepseek-v3",  # 只有v3可以结构化输出，其他的不支持with_structured_output这种默认格式化输出
                    temperature=1.3,
                    rate_limiter=rate_limiter)

# llm.with_structured_output(PydanticModel), 告诉模型结构化输出，返回结构化数据
model_with_structure = llm3.with_structured_output(Movie)
# 记得不要直接用llm3, 要用model_with_structured.invoke()
# resp = model_with_structure.invoke("提供电影盗梦空间的信息")
# print(resp)


# 通过提示词+解析器自定义格式化输出，适用所有模型
# 这里要把question写到template里面才行，否则它直接把template给到大模型了，没有把问题给大模型
template = """
尽可能回答用户的所有电影问题，你必须输出一个至少包含title, year, director三个key的JSON对象，title是电影名称，year是上映年份，director是导演
用户的问题是: {question}
"""
promot = ChatPromptTemplate.from_template(template)
chain = promot | model | SimpleJsonOutputParser()  # 使用管道把结果返回给Parser解析器解析
# resp = chain.invoke({"question": "提供电影盗梦空间的信息"})  # 这里不是input=xxx, 而是question相关的字典
# print(resp)
