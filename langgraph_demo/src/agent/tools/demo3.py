# 通过继承BaseTool继承工具
from typing import Any, List, Dict, Type
import requests
from langchain.agents import create_agent
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from pydantic import create_model, Field, BaseModel
from agent.utils.env_utils import Search_base_url, Metaso_API_KEY, QWen_Base_URL, QWen_API_KEY

# 继承BaseTool就需要把name, description, args_schema, return_direct定义为类属性，覆盖父类的属性
# 记住这种用类的方式必须要求类型注解，这些是覆盖了父类里面的字段，没有类型注释Pydantic会报错
class SearchDemo(BaseTool):
    name: str = "search_tool"
    description: str = "搜索互联网上公开的内容"
    args_schema: Type[BaseModel] = create_model("ToolArgSchema", query=(str, Field(..., description="搜索内容")))
    return_direct: bool = False   # 是否以工具输出直接作为大模型输出

    # 这里_run的结果就是args_schema定义的参数
    def _run(self, query: str) -> List[Dict[str, Any]]:
        return self.do_search(query)

    @staticmethod
    def do_search(query: str) -> List[Dict[str, Any]]:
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
        resp = requests.post(Search_base_url, headers=headers, json=payload)
        return resp.json()['webpages']


llm = ChatOpenAI(base_url=QWen_Base_URL, api_key=QWen_API_KEY, temperature=0.9, model="qwen3-max")
graph = create_agent(llm, tools=[SearchDemo()])

if __name__ == "__main__":
    res = graph.invoke(input={"messages": [{"role": "user", "content": "中国最好看的女明星是谁"}]})
    print(res)
