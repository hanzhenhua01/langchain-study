# faiss向量数据库
# 安装 pip install faiss-cpu
from typing import List
from langchain_core.documents import Document

from langchain_community.vectorstores import FAISS
from openai import OpenAI
from langchain_core.embeddings import Embeddings

from agent.utils.env_utils import QWen_Base_URL, QWen_API_KEY


class QwenEmbedding(Embeddings):
    def __init__(self):
        self.model = "text-embedding-v4"
        self.client = OpenAI(
            api_key=QWen_API_KEY,
            base_url=QWen_Base_URL
        )

    def embed_documents(self, texts: List[str]):
        texts = [text if text.strip() else " " for text in texts]
        response = self.client.embeddings.create(
            model=self.model,
            input=texts
        )
        return [data.embedding for data in response.data]

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]


documents = [
    Document(
        page_content="苹果是一种富含维生素C的水果，常被用于制作果汁和沙拉。",
        metadata={
            "source": "https://example.com/fruit/apple",
            "category": "food",
            "author": "营养百科",
            "created_at": "2025-01-10",
            "doc_id": "doc_001"
        }
    ),
    Document(
        page_content="特斯拉公司由埃隆·马斯克领导，专注于电动汽车和可再生能源产品。",
        metadata={
            "source": "https://example.com/company/tesla",
            "category": "tech",
            "author": "科技前沿",
            "created_at": "2025-02-15",
            "doc_id": "doc_002"
        }
    ),
    Document(
        page_content="杭州是中国浙江省的省会，以西湖和龙井茶闻名于世。",
        metadata={
            "source": "https://example.com/travel/hangzhou",
            "category": "travel",
            "author": "旅行指南",
            "created_at": "2024-11-20",
            "doc_id": "doc_003"
        }
    ),
    Document(
        page_content="Python 是一种高级编程语言，广泛应用于数据分析、人工智能和Web开发。",
        metadata={
            "source": "https://example.com/dev/python",
            "category": "programming",
            "author": "开发者社区",
            "created_at": "2025-03-01",
            "doc_id": "doc_004"
        }
    ),
    Document(
        page_content="量子计算机利用量子比特进行并行计算，有望在密码学和药物研发中带来突破。",
        metadata={
            "source": "https://example.com/science/quantum",
            "category": "science",
            "author": "科学杂志",
            "created_at": "2024-12-05",
            "doc_id": "doc_005"
        }
    ),
    Document(
        page_content="《三体》是刘慈欣创作的科幻小说，获得了雨果奖最佳长篇小说奖。",
        metadata={
            "source": "https://example.com/book/three_body",
            "category": "literature",
            "author": "读书笔记",
            "created_at": "2025-01-25",
            "doc_id": "doc_006"
        }
    ),
    Document(
        page_content="通义千问（Qwen）是阿里巴巴推出的超大规模语言模型，支持多轮对话和代码生成。",
        metadata={
            "source": "https://example.com/ai/qwen",
            "category": "ai",
            "author": "AI观察",
            "created_at": "2025-02-28",
            "doc_id": "doc_007"
        }
    ),
    Document(
        page_content="北京冬奥会于2022年举办，主题口号是‘一起向未来’。",
        metadata={
            "source": "https://example.com/sport/beijing_olympics",
            "category": "sport",
            "author": "体育快讯",
            "created_at": "2022-02-20",
            "doc_id": "doc_008"
        }
    ),
    Document(
        page_content="FAISS 是 Facebook 开源的高效相似性搜索库，适用于大规模向量检索。",
        metadata={
            "source": "https://example.com/tool/faiss",
            "category": "tool",
            "author": "工程师手册",
            "created_at": "2024-10-12",
            "doc_id": "doc_009"
        }
    ),
    Document(
        page_content="百炼平台提供一站式大模型开发与部署服务，支持RAG、Agent等多种应用场景。",
        metadata={
            "source": "https://bailian.console.aliyun.com",
            "category": "cloud",
            "author": "阿里云文档",
            "created_at": "2025-03-10",
            "doc_id": "doc_010"
        }
    )
]

vector_store = FAISS.from_documents(documents, embedding=QwenEmbedding())


def test_query():
    result = vector_store.similarity_search("人工智能", k=2)
    for doc in result:
        print(doc.page_content)
        print(doc.metadata)

def test_save():
    # 把向量数据持久化，写入磁盘
    vector_store.save_local("./faiss_db")


def test_load():
    # 从磁盘中加载向量数据
    vector_store_new = FAISS.load_local("./faiss_db", embeddings=QwenEmbedding(), allow_dangerous_deserialization=True)
    result = vector_store_new.similarity_search_with_score("人工智能", k=2)  # 返回带分数的结果
    for res, score in result:
        print(type(res))
        print(res)
        print(score)

    # 搜索的时候带着metadata的字段去过滤，这里根据category去搜索
    result = vector_store_new.similarity_search_with_score("最优秀的语言", k=2, filter={"category": "programming"})
    print(result)
    vector_store_new.delete([result[0][0].id])   # 根据id删除记录
test_load()
