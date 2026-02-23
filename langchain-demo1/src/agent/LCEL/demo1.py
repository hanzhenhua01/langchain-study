# 提示词 --> llm --> 文本 --> 提示词2 --> llm --> 评分
from typing import Dict
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

from agent.llm.llm import get_llm

llm = get_llm("qwen3-max")
prompt1 = PromptTemplate.from_template("给我写一篇关于{key_word}的{type}, 字数不超过{count}")
prompt2 = PromptTemplate.from_template("请对以下内容进行评分，1-10分，数字越小越差：{text}")

# 利用大模型生成文章并发挥
chain1 = prompt1 | llm | StrOutputParser()
chain2 = prompt2 | llm | StrOutputParser()
# chain = chain1 | RunnableLambda(func=lambda x: {"text": x}) | chain2   # 因为第一个输出是字符串，第二个prompt需要字典，且key需要text, 所以这里需要一个中间节点把字符串转成字典
chain = {"text": chain1} | prompt2 | llm | StrOutputParser() # 可以直接把chain1包装成字典
# res = chain.invoke({"key_word": "机器学习", "type": "文章", "count": 100})
# print(res)

# 改造，在不单独执行chain1的情况下打印出chain1的结果, 使用一个函数作为单独节点
def print_test(x: str) -> Dict[str, str]:
    print(x)
    return {"text": x}           # 可以在这里凑出字典返回，也可以返回字符串

chain1 = prompt1 |llm | StrOutputParser() | RunnableLambda(func=print_test)
chain = chain1 | chain2
res = chain.invoke({"key_word": "机器学习", "type": "文章", "count": 100})
print(res)
