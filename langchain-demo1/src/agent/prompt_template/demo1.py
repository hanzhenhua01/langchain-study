from langchain_core.prompts import PromptTemplate
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_openai import ChatOpenAI
from agent.utils.env_utils import QWen_API_KEY, QWen_Base_URL

prompt_template = PromptTemplate.from_template("帮我生成一个简短的,关于{topic}的报幕词")
# 就是一个format传参， 把topic传给模板
resp = prompt_template.invoke({"topic": "相声"})
# print(resp)

message = [
    ('system', '你是一个智能助手'),
    ('human', '请介绍一下什么是深度学习')
]

llm = ChatOpenAI(
    model="qwen3-max",
    api_key=QWen_API_KEY,
    base_url=QWen_Base_URL,
    temperature=0.9,
    rate_limiter=InMemoryRateLimiter(requests_per_second=10, max_bucket_size=10)
)

# resp = llm.invoke(message)
# print(resp)

# 链式调用
chain = prompt_template | llm
resp = chain.invoke({"topic": "相声"})
print(resp)


