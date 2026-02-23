from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate
from langchain_openai import ChatOpenAI

from agent.utils.env_utils import QWen_Base_URL, QWen_API_KEY

examples = [
    # 这里有两个key：question和answer， 到时候传入的from_template中会带上这两个key, 然后按照template的format把value填充上去作为案例给大模型学习
    # 这里每个dict可以有多个kv对，只要再from_template里面用到了就行，否则写了也没用处
    {
        "question": "张三和李四谁活的更久",
        "answer": """
        是否需要后续问题：是。
        后续问题：张三活了多久
        中间答案：77岁
        后续问题：李四活了多久？
        中间答案：88岁
        所以最终答案是：李四
        """
    },
    {
        "question": "马云和马化腾谁更有钱",
        "answer": """
        是否需要后续问题：是。
        后续问题：马云的资产是多少？
        中间答案：1300亿。
        后续问题：马化腾的资产是多少？
        中间答案：2600亿
        所以最终答案是：马化腾
        """
    }
]

llm = ChatOpenAI(
    model="qwen3-max",
    base_url=QWen_Base_URL,
    api_key=QWen_API_KEY,
    temperature=0.9
)

base_template = PromptTemplate.from_template("问题：{question}\n{answer}")   # 这个question/answer占位符要和examples示例里面一样

# 要让大模型学习提示词示例，需要使用FewShotPromptTemplate
# examples列表必须是[{k1:v1,k2:v2}, {k1:v1,k2:v2}]形式，这样from_template的时候用对应的k,就能找到value, 比如key为question和answer
# 分别找到question和answer对应的value，然后组成“问题：key\n value”的形式，把多组例子提供给大模型
# 真正用户的问题是下面的input, 输入给大模型的是问题：xxxxx， input是占位符变量
final_template = FewShotPromptTemplate(
    examples=examples,
    example_prompt=base_template, # 提示词示例
    suffix="问题：{input}",  # 用户的问题模板
    input_variables=["input"]  # 用户问题的变量，他会填入suffix中，也可以不加变量，suffix直接把问题写完整
)
# 大模型最终把example_prompt和example组合以后作为提示词，然后最后再拼接suffix和variable的format一起提供给大模型，如下所示
chain = final_template | llm
resp = chain.invoke({"input": "中国和加拿大哪个面积大"})
print(resp)

print(final_template.format(input="中国和加拿大哪个面积大"))
# 输出如下
'''
问题：张三和李四谁活的更久

是否需要后续问题：是。
后续问题：张三活了多久
中间答案：77岁
后续问题：李四活了多久？
中间答案：88岁
所以最终答案是：李四

问题：马云和马化腾谁更有钱

是否需要后续问题：是。
后续问题：马云的资产是多少？
中间答案：1300亿。
后续问题：马化腾的资产是多少？
中间答案：2600亿
所以最终答案是：马化腾

问题：中国和加拿大哪个面积大
'''



final_template2 = FewShotPromptTemplate(
    examples=examples,
    example_prompt=base_template,
    suffix="问题：唐朝和宋朝哪个存在的时间更长"
)
chain2 = final_template2 |llm
resp = chain2.invoke({})  # 不再传入变量，因为没有占位符需要替换
print(resp)
