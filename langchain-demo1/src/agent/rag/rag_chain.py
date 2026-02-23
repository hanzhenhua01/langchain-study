# rag, 增强检索生产
# 上下文感知的rag demo
# 所谓的上下文感知就是，比如先和大模型聊天，A股票的走势，然后问他这个股票的价格是多少
# 如果直接去搜数据库，数据库并不知道这个股票是什么，所以需要先使用历史记录去访问大模型，让大模型生成query, 然后搜向量数据库
# 搜出来结果后再放到提示词模板里面提供给大模型让大模型回答
import bs4
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import FAISS
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from agent.utils.env_utils import QWen_API_KEY, QWen_Base_URL


llm = ChatOpenAI(
    model="qwen3-max",
    temperature=0.9,
    streaming=False,
    api_key=QWen_API_KEY,
    base_url=QWen_Base_URL
)


class QwenEmbedding(Embeddings):
    def __init__(self, batch_size: int = 10):   # 千问默认一次插入的文档数量不超过10个，所以大于10个需要分批处理
        self.model = "text-embedding-v4"
        self.batch_size = batch_size
        self.client = OpenAI(base_url=QWen_Base_URL, api_key=QWen_API_KEY)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        texts = [text if text.strip() else " " for text in texts]
        embeddings = []
        i, l = 0, len(texts)
        while i < l:
            text_batch = texts[i:i+self.batch_size]
            response = self.client.embeddings.create(
                model=self.model,
                input=text_batch
            )
            i += self.batch_size
            embeddings.extend([data.embedding for data in response.data])
        return embeddings

    def embed_query(self, text: str) -> list[float]:
        response = self.client.embeddings.create(
            model=self.model,
            input=[text]
        )
        return response.data[0].embedding


def create_dense_db():
    loader = WebBaseLoader("https://lilianweng.github.io/posts/2023-06-23-agent/",
                            bs_kwargs = dict(
                                parse_only=bs4.SoupStrainer(
                                    class_=("post-content", "post-title", "post-header")
                                )
                            ))
    doc_list = loader.load()
    text_spliter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_spliter.split_documents(doc_list)
    print("doc数量：", len(splits))

    vector_store = FAISS.from_documents(splits, embedding=QwenEmbedding())
    vector_store.save_local("./faiss_db")


# create_dense_db()

system_prompt = """
给定聊天历史和最新的用户问题(可能引用聊天历史中的上下文)
将其重新表述为一个独立的问题(不需要聊天历史也能理解)
不需要回答问题，只需在需要时重新表述问题，否则保持原样
"""
# 提示词模板
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),  # 上下文感知的检索，需要传入历史
        ("human", "{input}")
    ]
)


# 创建向量数据库的检索器
vector_store = FAISS.load_local("./faiss_db", embeddings=QwenEmbedding(), allow_dangerous_deserialization=True)
retriever = vector_store.as_retriever(search_kwargs={"k": 2})
# 创建上下文感知的检索器, 先从上下文记录生成新问题，然后用新问题去搜索向量数据库
history_aware_retriever = create_history_aware_retriever(llm, retriever, prompt)  # 它的prompt是生成的search query

# RAG部分
rag_system_prompt = """
你是一个问答任务助手
使用以下检索到的上下文来回答问题
如果不知道答案，就说你不知道
回答最多三句话，保持简介

{context}
"""
# 把从向量库和上下文里面检索到的document放在context处
qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", rag_system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}")
    ]
)

# 创建文档处理链, 它要求prompt中必须有context占位符，invoke的时候把docs写入context的位置, 然后调用大模型进行最终的回答
question_chain = create_stuff_documents_chain(llm, qa_prompt)

rag_chain = create_retrieval_chain(history_aware_retriever, question_chain)

store = {}
def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

rag_chain_with_history = RunnableWithMessageHistory(rag_chain,
                                                    get_session_history,
                                                    input_messages_key='input',
                                                    history_messages_key='chat_history',
                                                    output_messages_key='answer') # 为了方便直接输出answer, 不用再取content

resp1 = rag_chain_with_history.invoke({'input': "What is Task Decomposition"}, config={"configurable": {"session_id": "user1"}})
print(resp1['answer'])
resp2 = rag_chain_with_history.invoke({'input': "What are common ways of doing it"}, config={"configurable": {"session_id": "user1"}})
print(resp2['answer'])


# 分析一下代码的执行顺序
"""
1.RunnableWithMessageHistory注入聊天历史，然后把chat_history都传入模板以后传给rag_chain, {'input':xxx, 'chat_history': [xxx]}
2.rag_chain调用history_aware_retriever, 它会拿到input和chat_history写入重述问题的prompt, 然后调用大模型生成query, 再用query去查retrieve
3.rag_chain调用question_chain, rag把第一个chain的文档输出构造给第二个chain, {'input':xxx, 'chat_history': [xxx], 'context':xxx}
4.question_chain把context写入模板，调用大模型再生成一次回复 
"""