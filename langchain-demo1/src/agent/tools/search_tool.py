from contextlib import asynccontextmanager
import asyncio
import httpx
from typing import List, Dict, Any
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from agent.utils.env_utils import Metaso_API_KEY, Search_base_url


@asynccontextmanager
async def httpx_client(timeout: int = 30, verify: bool = False, headers: dict = None):
    async with httpx.AsyncClient(timeout=timeout, verify=verify, headers=headers) as client:
        yield client


@tool("web_search2", parse_docstring=True)  #要解析docstring, 要传入parse_docstring=True
async def web_search2(query: str) -> List[Dict[str, Any]]:
    """This function takes a query as input and returns a list of links to webpages that match the query.

    Args:
        query: 需要搜索的关键词

    Returns:
        返回搜索的结果信息，是一个列表，里面包含title, snippet等
    """
    # 上面这个docstring就和@tool里面的description一样, 他是工具的描述，让大模型来做决策，如果@tool里面不传description, 可以直接使用docstring
    # @tool里面的description和docstring有一个就可以，不要两种都写
    # 如果要使用docstring, 需要在@tool里面传入parse_docstring=True, 否则使用默认值False
    # 这个docstring必须按照格式去写，Args, Returns必须大写，且中间必须用一个空行分割，它是用正则解析的
    return await browser_search(query)


class SearchArgs(BaseModel):
    query: str = Field(..., description="需要查询的内容")   # 参数名和参数描述，然后可以传入args_schema=SearchArgs

@tool(name_or_callable="web_search1",
      description="This function takes a query as input and returns a string of the query.",
      args_schema=SearchArgs,
      parse_docstring=False)  # 这里没有docstring, 直接使用默认值False
async def web_search1(query: str) -> List[Dict[str, Any]]:
    return await browser_search(query)


async def browser_search(query: str) -> List[Dict[str, Any]]:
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

    async with httpx_client(headers=headers) as client:
        resp = await client.post(Search_base_url, json=payload)
        return resp.json()['webpages']


if __name__ == '__main__':
    webpages = asyncio.run(browser_search("谁是中国最美的女明星"))
    print(webpages)
