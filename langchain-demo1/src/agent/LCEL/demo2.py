# 用户输入选餐厅的要求 -> 大模型总结用户需求 -> 让大模型挑选三个餐厅 -> 给出每一个的推荐理由
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from agent.llm.llm import get_llm

llm = get_llm("qwen3-max")
prompt1 = ChatPromptTemplate.from_template(
    "用户输入了一些餐厅偏好: {input}\n"
    "请把用户偏好总结成清晰需求"
)

prompt2 = ChatPromptTemplate.from_template(
    "基于用户需求: {input}\n"
    "推荐三家合适的餐厅，并说明理由"
)

prompt3 = ChatPromptTemplate.from_template(
    "以下是三个餐厅的推荐理由: \n{input}\n"
    "请总结成2-3句话，让用户快速参考"
)

chain = prompt1 | llm | prompt2 | llm | prompt3 | llm | StrOutputParser()
favor = "我想在杭州吃东北菜，价格100-300元，好吃，好评，差评少，周末人不多，不用排队；我喜欢安静，最好旁边风景好"
res = chain.invoke({"input": favor})
print(res)

# 这里来分析一下为什么只有第一个invoke传入了input参数，后面的prompt里面的input都被自动填充了呢
# 因为这是langchain自己的行为，对于chatPromptTemplate.invoke这种需要dict类型的input，他会检验传入的是否dict
# 如果不是dict，会转成{"input": value}, 所以这的几个prompt都被执行了
# 但如果是RunnableLambda, LLM, StrOutput这种类型，它接受任意类型参数，不要求dict, 它就不会转
# 所以RunnableLambda可以传入单个参数的函数，invoke可以直接传入函数参数

