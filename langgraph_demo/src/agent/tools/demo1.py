from langchain_core.tools import tool, StructuredTool
from pydantic import BaseModel, Field
from sqlalchemy.sql.annotation import Annotated


class calArgs(BaseModel):
    a: float = Field(description="参数1")
    b: float = Field(description="参数2")


# args_schema可以传入一个Pydantic对象, Pydantic对象用Field来表示参数，可以加上参数描述
@tool("calculate", description="This function takes two numbers as input and returns their calculate result.", args_schema=calArgs)
def calculate(a: float, b: float) -> float:
    return (a + b) * (b - a)


# 使用这种方法定义工具，就不用专门定义一个参数类，也不用传入args_schema参数
@tool("calculate2", description="This function takes two numbers as input and returns their calculate result.")
def calculate2(a: Annotated[float, "第一个输入参数"],
               b: Annotated[float, "第二个输入参数"]) -> float:
    return (a + b) * (b - a)


# 除了@tool之外，还可以使用StructuredTool.from_function()来定义工具，传入工具名称，描述，args_schema参数，return_direct参数, 和@tool效果一样
def calculate3(a: float, b: float) -> float:
    return (a + b) * (b - a)
# 这些工具被加了@tool之后，就像llm一样可以直接调用.invoke()来调用工具，直接传入参数即可
# 比如calculate.invoke(input={"a": 1,"b":2}), calculate2.invoke(input={"a":1, "b":2})
# 使用cal.invoke()同步调用, cal.ainvoke()异步调用
def test_print():
    print(calculate.name)
    print(calculate.description)
    print(calculate.args_schema)
    # model_json_schema只有在args_schema为Pydantic对象时才能调用，字典不能调用
    # print(calculate.args_schema.model_json_schema())
    print(calculate.return_direct)

    print("---------------------")
    print(calculate2.name)
    print(calculate2.description)
    print(calculate.args_schema)
    print(calculate2.return_direct)
    # 使用这种Annotated也不能调用args_schema.model_json_schema(), 只有Pydantic对象才能用
    # print(calculate2.args_schema.model_json_schema())
    print(calculate.invoke(input={"a": 1, "b": 2})) # invoke的参数只支持字符串，字典，不支持传入元组
    # 这个不能调用，它要求必须是Annotated类型，但我传入的是float类型
    # print(calculate2.invoke({"a": 1, "b": 2}))
    calculater = StructuredTool.from_function(calculate3, name="calculate3", args_schema=calArgs, return_direct=False)
    print(calculater.invoke(input={"a": 1, "b": 2}))
    res = calculater.ainvoke(input={"a": 1, "b": 2})

if __name__ == "__main__":
    test_print()
