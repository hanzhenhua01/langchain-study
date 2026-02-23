# 如何在总结的时候不要动数据库，只做总结，数据库的基础消息不能删除

from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory, RunnablePassthrough
from typing import Dict, Any, List

from agent.llm import get_llm


llm = get_llm(model="qwen3-max")
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "你是一个智能助手，请尽可能回答用户的问题"),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", "{input}")
    ]
)

def get_history(session_id: str) -> SQLChatMessageHistory:
    return SQLChatMessageHistory(
        session_id=session_id,
        table_name="chat_history",
        connection_string="mysql+pymysql://root:123456@localhost:3306/test",
    )


def summarize_messages(current_input: Dict[str, Any]) -> List[BaseMessage]:
    session_id = current_input["session_id"]
    history = get_history(session_id)
    messages = history.messages

    last_two_messages = messages[-2:]
    remain_messages = messages[:-2]

    summarize_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "请把以下对话历史压缩为条保留关键信息的摘要消息"),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "请生成包含上述对话核心内容的摘要，保留重要事实和决策")
        ]
    )
    summarize_chain = summarize_prompt | llm
    if len(messages) > 2:
        summarize = summarize_chain.invoke({"chat_history": remain_messages})
        return [summarize, *last_two_messages]
    else:
        return last_two_messages


# 经过debug发现，RunnableWithMessageHistory的input里面确实是三条，一条总结，两条最后消息，不是把历史记录都读出来传进去
# 但是运行结束，又会把新的历史记录写入数据库；这里它看起来用了用户输入的chat_history, 同时也调用了数据库的get_history; 不知道怎么设计的
chain = prompt | llm
# 这里传入history_messages_key="chat_history", 而下面的RunnablePassthrough.assign也传入了chat_history这个key, 所以它会用用户输入的三条消息给大模型
# 而不是把数据库都读出来传给大模型
# 大模型说，chain_with_history也会调用get_history, 但是是为了写入消息；而给大模型的消息，是用户输入的，直接写到提示词模板
chain_with_history = RunnableWithMessageHistory(chain, get_history, input_messages_key="input", history_messages_key="chat_history")
final_chain = (RunnablePassthrough.assign(chat_history=summarize_messages)) | chain_with_history

res1 = final_chain.invoke({"input": "你好，我叫韩振华", "session_id": "user123"}, config={"configurable": {"session_id": "user123"}})
print(res1)
res2 = final_chain.invoke({"input": "我叫什么", "session_id": "user123"}, config={"configurable": {"session_id": "user123"}})
print(res2)
res3 = final_chain.invoke({"input": "有和我同名的名人吗", "session_id": "user123"}, config={"configurable": {"session_id": "user123"}})
print(res3)

"""
get_history你返回什么对象不重要，只要它实现了 BaseChatMessageHistory 接口。
这里.messages 属性可以随便实现（甚至返回空列表），因为 RunnableWithMessageHistory 根本不用它（只要你自己通过 assign 提供了 chat_history）。
但是还需要通过get_history返回的对象写入数据，所以要实现add message相关的几口
真正关键的是 .add_user_message 和 .add_ai_message —— 这里你可以写 MySQL、ES、MongoDB、日志文件、发消息队列……任意逻辑！
"""
