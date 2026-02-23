from typing import TypedDict, Literal

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from agent.utils.env_utils import QWen_API_KEY, QWen_Base_URL


llm = ChatOpenAI(
    model="qwen3-max",
    temperature=0.9,
    api_key=QWen_API_KEY,
    base_url=QWen_Base_URL,
)

class State(TypedDict):
    joke: str  # 生成笑话内容
    topic: str  # 用户指定的主题
    feedback: str  # 改进建议
    funny_or_not: str  # 幽默评级


# 第一个参数是state, 也可以传入第二个参数config, 如果需要大模型有记忆，就传入config带上thread_id
def generator_func(state: State):
    prompt = (
        f"根据反馈改进笑话： {state["feedback"]}\n 主题：{state["topic"]}" if state.get("feedback")
        else f"创作一个关于{state["topic"]}的笑话"
    )
    chain = llm | StrOutputParser()
    # 这里要搞清楚，graph的invoke需要input=State.model_dump()这种； PromptTemplate只需要input={key: value}, key是在prompt里面定义的
    # RunnableLambda的invoke可以是input=任何参数；
    # llm的invoke要求是PromptValue, str, or list of BaseMessages，即字符串，BaseMessages的列表，而不是dict, 也可以是提示词模板的from_template返回值
    # 而这chain就是llm节点，没有使用promptTemplate.from_template, 所以invoke可以是任何参数，不需要"messages", 也不需要prompt里面定义的key
    resp = chain.invoke(input=[HumanMessage(content=prompt)])
    # 这里也可以直接用resp.content, 因为它就是一个AIMessage
    return {"joke": resp}   # 返回值"joke"是State里面定义的一个key, 这里没有定义reducer, 它会默认覆盖操作


class Feedback(BaseModel):
    grade: Literal["funny", "not_funny"] = Field(description="判断笑话是否幽默, 枚举值funny, not_funny")
    feedback: str = Field(description="如果不幽默，提供改进意见", examples=["可以加入某些双关语或意外结局"])


def evaluator_func(state: State):
    runnable = llm.with_structured_output(Feedback)
    # 这里因为已经有了with_structured_output, 且参数都有注释，所以不需要在提示词再写返回值，
    # 否则就需要在prompt中让大模型返回grade, feedback，然后调用JsonOutputParser
    prompt = (
        f"评估此笑话的幽默程度： {state["joke"]}\n"
        "注意：幽默应该包含意外性或巧妙措辞"
    )
    resp = runnable.invoke(prompt)  # resp返回来就是一个Pydantic类，直接使用属性即可
    return {"funny_or_not": resp.grade, "feedback": resp.feedback}


def router_func(state: State) -> str:
    if state.get("funny_or_not", None) == "funny":
        return END
    return "generator"


graph = StateGraph(State)
graph.add_node("generator", generator_func)
graph.add_node("evaluator", evaluator_func)
graph.add_edge(START, "generator")
graph.add_edge("generator", "evaluator")
# 以下两种写法都可以，区别在于router_func中返回真实节点名称，那么就不需要传入path_map, graph能自己找到对应节点
# 如果router_func返回了节点标识，那么path_map就需要传入映射
# graph.add_conditional_edges("evaluator", router_func)
graph.add_conditional_edges("evaluator", router_func, {"generator": "generator", END: END})
# 使用graph.compile()编译图
app = graph.compile()

# 核心: graph.invoke要求输入一个State对应的字典，而不是{"messages": xxx}; 只是因为很多graph没有自定义state,
# 默认的MessageState自带了"messages", 所以传入input={"messages": [BaseMessage]}, 这里的自定义state没有"messages"字典
state = {"topic": "Python"}
resp = app.invoke(input=state)
print(resp)
