# 持久化历史记录, 使用mysql存储历史记录
# 存放在mysql+pymysql://root:123456@localhost:3306/test
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_community.chat_message_histories import SQLChatMessageHistory
from agent.llm import get_llm
from typing import Dict


llm = get_llm(model="qwen3-max")

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "你是一个智能助手，请尽可能回复用户的所有消息"),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", "{input}")
    ]
)

# 使用SQLChatMessageHistory，来调用mysql储存和查询历史记录
def get_history(session_id: str) -> SQLChatMessageHistory:
    return SQLChatMessageHistory(
        session_id=session_id,
        table_name="chat_history",
        connection_string="mysql+pymysql://root:123456@localhost:3306/test",
    )

chain = prompt | llm
chain_with_history = RunnableWithMessageHistory(chain, get_history, input_messages_key="input", history_messages_key="chat_history")
#想要让它带上历史记录，就必须传入config=configurable: {"session_id": "idxxx"}
res1 = chain_with_history.invoke({"input": "你好，我叫韩振华"}, config={"configurable": {"session_id": "user1"}})
print(res1)
res2 = chain_with_history.invoke({"input": "历史上和我同姓的有那些名人"}, config={"configurable": {"session_id": "user1"}})
print(res2)
# 这时候查看Mysql, 它已经自动建表并存入历史记录；查看总条数，一共有4条，因为2轮对话一共两个HumanMessage, 两个AIMessage
