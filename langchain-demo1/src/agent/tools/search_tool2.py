import httpx
from contextlib import asynccontextmanager
from typing import List, Dict, Any, Type
from langchain_core.tools import BaseTool
from agent.utils.env_utils import Metaso_API_KEY, Search_base_url
from pydantic import BaseModel, Field


class SearchArgs(BaseModel):
    query: str = Field(..., description="需要查询的内容")


# 第二种定义tool的方式是继承BaseTool重写，这种比较适用于复杂一点的工具
# 重写它的_run函数实现tool的执行
class WebSearchTool(BaseTool):
    """A tool that searches the web for information."""
    # BaseTool里面_run是抽象方法，想要调用就必须重写
    # 但这里重写def _run, 就无法调用异步函数了，必须重写_arun
    # 它原本的arun函数只是把self._run 使用run_in_executor了, 是因为它默认_run里面会有阻塞调用比如requests等，
    # 但是异步就不需要了，直接写逻辑就行
    name: str = "web_search" # 定义工具名称
    description: str = "This function takes a query as input and returns a list of links to webpages that match the query."
    args_schema: Type[BaseModel] = SearchArgs  # 这里一定要加上类型注释，否则会报错
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    # 这个和java一样，子类必须实现所有抽象方法，java子类也是抽象类时可以不用实现
    def _run(self, query: str) -> None:
        raise NotImplemented

    async def _arun(self, query: str) -> List[Dict[str, Any]]:
        return await self.browser_search(query)

    @asynccontextmanager
    async def httpx_client(self, timeout: int = 30, verify: bool = False, headers: dict = None):
        async with httpx.AsyncClient(timeout=timeout, verify=verify, headers=headers) as client:
            yield client

    async def browser_search(self, query: str) -> List[Dict[str, Any]]:
        # 国内网络不能访问tavily, copy了一个https://metaso.cn/search-api/playground搜索工具
        headers = {
            'Authorization': f'Bearer {Metaso_API_KEY}',  # headers带上官网上拿的api-key
            'Accept': 'application/json',
            'Content-Type': 'application/json'
        }

        payload = {
            "q": query,
            "scope": "webpage",
            "includeSummary": False,
            "size": "5",
            "includeRawContent": False,
            "conciseSnippet": False
        }

        async with self.httpx_client(headers=headers) as client:
            resp = await client.post(Search_base_url, json=payload)
            return resp.json()['webpages']
