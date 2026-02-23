from typing import List, Type
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool

from agent.utils.db_utils import db_manager


# 这里要注意，如果只定义_run方法，那么他会在内部使用asyncio.to_thread把阻塞方法放到线程中执行
# 但如果定义了_arun， 那就必须纯异步，不能有阻塞的，在_arun中调用pymsql会阻塞线程报错，要么改用异步客户端，要么把db_utils中的阻塞操作都放到线程中执行，asyncio.to_thread()

class ListTableTool(BaseTool):
    name: str = "sql_db_list_tables"  # 工具名称
    description: str = "列出mysql中所有表名"  # 工具描述
    # 工具无参数，不用定义args_schema

    def _run(self) -> List[str]:
        return db_manager.get_table_names()

    async def _arun(self) -> List[str]:
        return await db_manager.aget_table_names()


class TableSchemaArgs(BaseModel):
    table_names: List[str] = Field(..., description="表名的列表")


class TableSchemaTool(BaseTool):
    name: str = "sql_db_table_schema"
    description: str = "获取指定表结构信息, 输入的名称为表名的一个列表"
    arg_schema: Type[TableSchemaArgs] = TableSchemaArgs

    def _run(self, table_names: List[str]) -> str:
        table_list = [name.strip() for name in table_names]
        return db_manager.get_table_schema(table_list)

    async def _arun(self, table_names: List[str]) -> str:
        table_list = [name.strip() for name in table_names]
        return await db_manager.aget_table_schema(table_list)


class QuerySchema(BaseModel):
    query: str = Field(..., description="要执行的select语句")


class SQLQueryTool(BaseTool):
    name: str = "sql_db_query"
    description: str = "在mysql中执行sql select语句并返回查询的结果"
    args_schema: Type[QuerySchema] = QuerySchema

    def _run(self, query: str):
        if not query:
            raise ValueError("请输入有效的SQL查询")
        return db_manager.execute_query(query)

    async def _arun(self, query: str):
        if not query:
            raise ValueError("请输入有效的SQL查询")
        return await db_manager.aexecute_query(query)


class SQLQueryValidateTool(BaseTool):
    name: str = "sql_db_query_validate"
    description: str = "验证SQL查询语法是否正确"
    args_schema: Type[QuerySchema] = QuerySchema

    def _run(self, query: str):
        if not query:
            raise ValueError("请输入有效的SQL查询")
        return db_manager.validate_query(query)

    async def _arun(self, query: str):
        if not query:
            raise ValueError("请输入有效的SQL查询")
        return await db_manager.avalidate_query(query)


# 可以传入实例化对象，如果有自定义参数，也可以实例化以后再传入tools
sql_tools = [ListTableTool(), TableSchemaTool(), SQLQueryTool(), SQLQueryValidateTool()]


if __name__ == "__main__":
    print(ListTableTool().invoke({}))  # 直接调用tool.invoke()或await tool.ainvoke()执行tool
