from langchain_core.messages import HumanMessage
from langchain_core.prompts import FewShotPromptTemplate, ChatPromptTemplate, MessagesPlaceholder, FewShotChatMessagePromptTemplate, PromptTemplate
from langchain_openai import ChatOpenAI

from agent.utils.env_utils import QWen_Base_URL, QWen_API_KEY

llm = ChatOpenAI(
    model="qwen3-max",
    base_url=QWen_Base_URL,
    api_key=QWen_API_KEY,
    temperature=0.9
)

"""
ChatPromptTemplate.from_messages和PromptTemplate.from_template的区别如下：
PromptTemplate: 适用于传统的文本补全模型，只处理单段纯文本, 单一字符串模板，不支持System角色
ChatPromptTemplate: 专为聊天模型(Chat Models)设计，支持多轮对话角色(system/user/assistant)，消息列表，每条消息带角色

template: "回答问题：{question}"
PromptTemplate.from_template(template)
最终：回答问题：中国首都是哪里

chat_prompt = ChatPromptTemplate.from_messages([
    ('system', '你是一个智能助手'),
    ('user', '{question}')
])
# 最终 messages 结构：
# [
#   {"role": "system", "content": "你是一个..."},
#   {"role": "user", "content": "中国的首都是哪里？"}
# ]
"""

promptTemplate = PromptTemplate.from_template("回答问题：{question}")
print(promptTemplate.invoke({"question": "中国的首都是哪里？"}))

chat_prompt = ChatPromptTemplate.from_messages([
    ('system', '你是一个智能助手'),
    ('user', '{question}',)
])
print(chat_prompt.invoke({"question": "中国的首都是哪里？"}))

chat_prompt2 = ChatPromptTemplate.from_messages([
    ('system', '你是一个智能助手'),
    MessagesPlaceholder(variable_name="question")
])
print(chat_prompt2.invoke({"question": [HumanMessage(content="孙悟空的师傅是谁")]}))
'''
text='回答问题：中国的首都是哪里？'
messages=[SystemMessage(content='你是一个智能助手', additional_kwargs={}, response_metadata={}), HumanMessage(content='中国的首都是哪里？', additional_kwargs={}, response_metadata={})]
以上两个print的输出如上，一个是text文本，另一个是SystemMessage, HumanMessage的数据结构
'''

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
# 这个input, output是和example的k-v对应上的，是给大模型学习的
prompt_template2 = PromptTemplate.from_template("questions:{input}\nanswer{output}")
few_shot_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=prompt_template2,
    suffix="questions: {input}",
    input_variables=["input"]
)
print(few_shot_prompt.invoke({"input": "4 and 4"}))
'''
text='questions:2 and 2\nanswer4\n\nquestions:3 and 4\nanswer7\n\nquestions: 4 and 4'
它是把模板拼接里面的关键字用examples里面的kv替换形成新的模板，然后再拼接问题即可
'''

chat_prompt_template2 = ChatPromptTemplate.from_messages(
    [
        ("system", "你是一个智能助手"),  # 这个可以在examples里面不加，要不然例子的就输进去很多遍system角色
        ("user", "{input}"),
        ("ai", "{output}")
    ]
)
few_shot_chat_prompt_template = FewShotChatMessagePromptTemplate(
    examples=examples,
    example_prompt=chat_prompt_template2,
)

few_shot_chat = ChatPromptTemplate.from_messages(
    [
        ("system", "你是一个智能助手"),
        few_shot_chat_prompt_template,
        ("user", "{input}")
    ]
)
print(few_shot_chat.invoke({"input": "4 and 4"}))
'''
SystemMessage(content='你是一个智能助手', additional_kwargs={}, response_metadata={}), HumanMessage(content='2 and 2', additional_kwargs={}, response_metadata={}), AIMessage(content='4', additional_kwargs={}, response_metadata
SystemMessage(content='你是一个智能助手', additional_kwargs={}, response_metadata={}), HumanMessage(content='3 and 4', additional_kwargs={}, response_metadata={}), AIMessage(content='7', additi
HumanMessage(content='4 and 4', additional_kwargs={}, response_metadata={})]
总体看下来是few_shot_chat比prompt_template多了一步，它学习完messages并没有直接把suffix和input传进去，FewShotPromptTemplate是直接把input, suffix即用户问题和examples一起传进去，然后invoke就合并了
而few_shot_chat并没有传，它需要重写ChatPromptTemplate.from_messages这样传一个占位符，表示用户输入，然后再invoke才能组合成功
'''

few_shot_chat_prompt_template2 = FewShotChatMessagePromptTemplate(
    examples=examples,
    example_prompt=chat_prompt_template2,
)

few_shot_chat2 = ChatPromptTemplate.from_messages(  # 这里是ChatPromptTemplate.from_messages, 把few_shot学习结果作为参数传进去，这里别用成FewShotPromptTemplate了
    [
        ("system", "你是一个智能助手"),
        few_shot_chat_prompt_template2,
        MessagesPlaceholder(variable_name="input")  # 占位符
    ]
)
print(few_shot_chat2.invoke({"input": [HumanMessage(content="4 and 4")]}))
'''
它和上面输出一样，这里为什么要用占位符呢，因为是为聊天准备的，input可以传入一个列表，把多轮对话的历史记录传进去，[AIMessage, HumanMessage, AIMessage, HumanMessage]这样就可以
而纯文本传输不能做到这样的效果
当然，历史记录还是需要保存的，比如mysql, es, 然后使用如conversation等做标记，把历史记录查出来统一写入这个PlaceHolder中给大模型
'''
# ChatPromptTemplate的example是两遍调用，先ChatPromptTemplate.from_messages把template传进去，
# 然后FewShotChatPromptTemplate, 把example和前面的结果传进去，这两步和PromptTemplate是一致的，第三次是多的
# 再来一次ChatPromptTemplate.from_messages再把few_shot结果和占位符传进去，而PromptTemplate第二次直接把suffix和variable传进去就结束了
