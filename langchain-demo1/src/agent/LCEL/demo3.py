# 需求：用户会问到各个领域的问题，根据不同的领域，定义不同的提示词模板，动态的选择合适的任务模板去执行
from typing import Dict

from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RouterRunnable

from agent.llm.llm import get_llm

llm = get_llm("qwen3-max")

# 不同的提示词模板
# 物理
physical_template = PromptTemplate.from_template(
    "你是一个物理学大师，擅长用简洁易懂的方式回答物理学问题，以下是问题内容：{input}"
)
# 数学
math_template = PromptTemplate.from_template(
    "你是一个数学大师，擅长分步骤解决数学问题，并提供详细的解决过程，以下是问题内容：{input}"
)
# 计算机
computer_template = ChatPromptTemplate.from_template(
    "你是一个计算机大师，擅长算法，数据结构，编程问题，以下是问题内容：{input}"
)
# 默认模板
default_template = ChatPromptTemplate.from_template(
    "输入问题无法归类，请直接回答: {input}"
)

physical_chain = physical_template | llm
math_chain = math_template | llm
computer_chain = computer_template | llm
default_chain = default_template | llm

# 动态路由的chain
def route(input_: Dict[str, str]) -> Dict[str, str]:
     """这个input是大模型输出的，大模型先判断用户的问题是什么类型，然后再把类型和原input输出, 比如{'type': 'physical', 'input': xxx}"""
     type_ = input_["type"]
     match type_:
         case "physical":
             return {"key": "physical", "input": input_["input"]}
         case "math":
             return {"key": "math", "input": input_["input"]}
         case "computer":
             return {"key": "computer", "input": input_["input"]}
         case "default":
             return {"key": "default", "input": input_["input"]}
         case _:
             return {"key": "default", "input": input_["input"]}

routeNode = RunnableLambda(func=route)

# 路由调度器
routers = RouterRunnable(runnables={
        "physical": physical_chain,
        "math": math_chain,
        "computer": computer_chain,
        "default": default_chain
    }
)

prompt = PromptTemplate.from_template(
    "不要回答用户的问题，根据用户的问题来判断问题的分类"
    "一共有物理，数学，计算机，其他，四种分类, 枚举值对应physical, math, computer, default"
    "你将返回一个json, 有两对key-value, 第一个key是问题类型type, value是类型枚举值"
    "第二个key是input, value就是用户输入的问题"
    "example: "
    "用户输入: '请简单介绍哥德巴赫猜想' "
    "大模型返回: {{'type': 'math', 'input': '请简单介绍哥德巴赫猜想'}}\n"
    
    "用户的输入为: {input}\n"
)
# 请注意，上面的示例必须用两个大括号{{}}, 如果用一个，他会被langchain当作一个输入，去匹配里面的key-value
# 请注意，这个RouterRunnable大模型说已经被废弃了，建议写成
def router1(input_: Dict[str, str]) -> str:
    type_ = input_["type"]
    print("type_ = ", type_)
    match type_:
        case "physical":
            return (physical_chain |StrOutputParser()).invoke(input_)
        case "math":
            return (math_chain |StrOutputParser()).invoke(input_)
        case "computer":
            return (computer_chain |StrOutputParser()).invoke(input_)
        case "default":
            return (default_chain |StrOutputParser()).invoke(input_)
        case _:
            return (default_chain |StrOutputParser()).invoke(input_)


chain = prompt | llm | JsonOutputParser() | routeNode | routers
chain2 = prompt | llm | JsonOutputParser() | RunnableLambda(func=router1)
question = {"input": "什么是黑体辐射"}
print(chain.invoke(question))
print(chain2.invoke(question))
question = {"input": "请简单介绍哥德巴赫猜想"}
print(chain.invoke(question))
question = {"input": "请介绍第一次世界大战的北京"}
print(chain.invoke(question))

