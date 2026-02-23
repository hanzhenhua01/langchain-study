# 多模态聊天机器人
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory

from agent.llm import get_llm
from typing import Dict


prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "你是一个智能助手，请尽可能回答用户的问题, 提供的聊天历史包含与你对话用户的相关信息"),
        MessagesPlaceholder(variable_name="chat_history", optional=True),  # 传入历史对话记录
        ("human", "{input}"),
    ]
)

llm = get_llm(model="qwen3-max")


# 存储聊天记录（内存，数据库）
# 因为AI会同时跟多用户聊天，所以这里可以理解为history_cache的key是conversation_id, value是一个列表，存放所有聊天记录
# 五种消息类型，
# SystemMessage:系统消息;  HumanMessage:用户信息;  AIMessage:AI消息;  FunctionMessage:函数消息;  ToolMessage:工具消息;
# 以上五种消息都是继承BaseMessage, 所以可以放在InMemoryChatMessageHistory中
history_cache: Dict[str, InMemoryChatMessageHistory] = {}

# 这里不需要手动添加消息，它获取到value后，执行，然后会把结果主动塞到InMemoryChatHistory中，不需要执行结束以后手动插入
# 当然，这里是内存保存消息，进程关闭以后，下一次访问就没有历史记录了，持久化保存还需要数据库
def get_session_history(conversation_id: str) -> InMemoryChatMessageHistory:
    if conversation_id not in history_cache:
        history_cache[conversation_id] = InMemoryChatMessageHistory()
    return history_cache[conversation_id]


def chain_with_message_history1() -> None:
    chain = prompt | llm  # 基础链
    # 创建带历史记录功能的处理链
    # 下面两个key，一个是用户输入消息的key, 另一个是历史记录的key, 都是prompt里面定义的占位符，把历史记录和invoke里面的input塞到prompt里面
    chain_with_message_history = RunnableWithMessageHistory(chain, get_session_history, input_messages_key="input",
                                                            history_messages_key="chat_history")
    # 所以这里历史记录可以用get_session_history, 也可以直接把chat_history和input都放到invoke的参数里面
    result1 = chain_with_message_history.invoke({"input": "你好"}, config={"configurable": {"session_id": "user123"}})
    print(result1)


def chain_with_message_history2() -> None:
    chain_with_message_history = RunnableWithMessageHistory(llm, get_session_history)
    result2 = chain_with_message_history.invoke(HumanMessage(content="你好"), config={"configurable": {"session_id": "user123"}})
    print(result2)


chain_with_message_history1()
# 以上两种方法都可以执行，一种是传入prompt|llm，即chain, 然后输入input_message_key, history_message_key, 他会把invoke里面的input取出来，然后history读出来
# 之后对应到prompt的占位符里面，传给大模型，这时候这两个key都是必须传入的
# 另一种是传入llm, 这时候invoke就不允许传入dict, 只能传入Message, 它就不用传入那两个input_messages_key和history_messages_key
