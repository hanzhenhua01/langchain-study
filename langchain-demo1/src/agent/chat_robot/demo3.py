# 上下文总结和剪裁
# 保留最近的两条消息；再往前的全部做个总结；然后传给大模型
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory, RunnablePassthrough

from agent.llm import get_llm
from typing import Dict, Any

llm = get_llm(model="qwen3-max")
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "你是一个智能助手，请尽可能回复用户所有的消息"),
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

def summarize_messages(current_input: Dict[str, Any]):
    session_id = current_input["session_id"]
    history: SQLChatMessageHistory = get_history(session_id)  # 根据session_id拿到历史记录
    messages = history.messages
    if len(messages) <= 2:
        return False
    last_two_messages = messages[-2:]
    remain_messages = messages[:-2]

    #把消息传给大模型做总结
    summary_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "请把以下对话历史压缩为一条保留关键信息的摘要消息"),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "请生成包含上述对话核心内容的摘要，保留重要事实和决策")
        ]
    )
    summary_chain = summary_prompt | llm
    summary_message = summary_chain.invoke({"chat_history": remain_messages})

    # 把history换成新的总结和最近两条
    history.clear()  # 查看数据库发现这里是把数据库的记录都删除了，然后又重新插入；但这样是不对的，这里只应该查出数据做摘要，但不能删掉记录
    history.add_message(summary_message)
    for msg in last_two_messages:
        history.add_message(msg)
    return True


chain = prompt | llm
chain_with_history = RunnableWithMessageHistory(chain, get_history, input_messages_key="input", history_messages_key="chat_history")
# RunnablePassthrough默认会把输入数据原样传递到下游，
# 而.assign方法会在保留原始输入的同时，通过指定键值对，（如messages_summarized=xxx)向输入字典中添加新字段
# 注意, assign里面的value必须是一个Runnable或者Callable，否则会报错，它不是把函数传给下游，而是直接调用函数，把函数返回值作为value传给下游
# 比如invoke了{"input": xxx}, assign会把参数{"input": xxx}作为参数传给callable, 然后拿到返回值value, 把key-value也加入参数字典，传给下一个链条
final_chain = (RunnablePassthrough.assign(summarized_messages=summarize_messages)) | chain_with_history
# 这里实际上已经调用了summarize_messages({"input": "你好，我叫韩振华", "session_id": "user123"})并拿到返回值
# 然后在第一个链已经修改了数据库记录的情况下；第二个链配置了get_history和session_id, 它去查记录的时候就会查到被删减过的记录
# 所以这里其实第一个链并没有多大作用，可以直接调用summarize_messages函数，然后再chain_with_history.invoke()即可实现相同的效果

resp = final_chain.invoke({"input": "你好，我叫韩振华", "session_id": "user123"}, config={"configurable": {"session_id": "user123"}})
print(resp)
resp = final_chain.invoke({"input": "我叫什么", "session_id": "user123"}, config={"configurable": {"session_id": "user123"}})
print(resp)
resp = final_chain.invoke({"input": "有和我同名的名人吗", "session_id": "user123"}, config={"configurable": {"session_id": "user123"}})
print(resp)
