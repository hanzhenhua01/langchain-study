# 标准节点：Runnable, 实际应用中大部分节点都是自己定义的
import time

from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_core.runnables import RunnablePassthrough
from langchain_core.tracers import Run


def test1(x: int) -> int:
    return x + 10

r1 = RunnableLambda(func=test1)  # 把函数封装成一个组件，使用RunnableLambda, 把它转换成Runnable
res = r1.invoke(3)
print(res)

# 批量调用
res = r1.batch([1, 2, 3])  # 批量调用r1组件，每个参数都调用一次，返回也是一个列表
print(res)

# 流式调用, 函数需要返回一个生成器
def test2(prompt: str):
    for i in prompt.split(" "):
        yield i
r2 = RunnableLambda(func=test2)  # 这里好像不能传入async def函数
res = r2.stream("hello llm")
for chunk in res:  # 流式的返回值就是生成器了，需要按生成器的读法，而不是直接读res
    print(chunk)

# 组合链，把多个节点组合成链，使用'|'
r1 = RunnableLambda(func=test1)
r2 = RunnableLambda(func=lambda x: x * 2) # 这里先不用流式, r2的输入就是来自r1的输出
chain1 = r1 | r2
res = chain1.invoke(3)
print(res)

# 并行节点
r1 = RunnableLambda(func=test1)
r2 = RunnableLambda(func=lambda x: x * 2)
#这里的key func1, func2是自定义的，它执行节点完毕后会输出一个字典，字典的key就是这里定义的key，value就是节点执行的结果
chain = RunnableParallel(func1=r1, func2=r2)  # 使用RunnableParallel组合多个节点并行执行
#这里invoke用的Input是r1, r2公用的
#其实就是把invoke的input参数直接当作入参输入给两个节点，这个入参可以是Any类型，但只有这一个，具体的是在函数内部自己取的，可以传入对象，数组，字典等
res = chain.invoke(2, config={"max_concurrency": 2}) # config设置最大并行数量
print(res)  # {'func1': 12, 'func2': 4}

# 打印链的图像
new_chain = chain1 | chain
new_chain.get_graph().print_ascii()


# 合并输入，并处理中间数据，输出字典，RunnablePassThrough: 允许传递输入数据，可以保持不变或添加额外的键值对，必须传入一个字典数据
r1 = RunnableLambda(func=lambda x: {'key1': x})
r2 = RunnableLambda(func=lambda x: x["key1"] + 10)  # 返回value+10
chain = r1 | r2
# r1返回了一个字典{"key1": 2}, 然后传给r1, r2使用dict["key1"]+10, 返回了12
res = chain.invoke(2)
print(res)

# 这是什么意思呢，先执行r1, 返回{"key1": 2}, 然后传给后面做为入参，而RunnablePassthrough.assign(new_key=r2), 它传入的key是自定义的，value必须是一个可执行函数
# 它会把r1返回的值作为参数传给value, 即r2并执行，然后拿到返回值，再给入参里面加一对k-v,即new-key:return-value, 所以这里拿到了new_key:12, 加入字典并返回
# assign: 允许添加键值对，必须传入一个字典数据
chain = r1 | RunnablePassthrough.assign(new_key=r2)
chain1 = r1 | RunnablePassthrough() | RunnablePassthrough.assign(new_key=r2)  # 和上面的完全一样，因为Passthrough没有传入任何key, 所以也不会做任何改变
res = chain.invoke(2)
res1 = chain1.invoke(2)
print(res)  #{"key1": 2, "new_key": 12}
print(res1) #{"key1": 2, "new_key": 12}

# 返回的dict怎么过滤某些key
# 通过这样的方式就可以在多个链之间过滤字典的某些key, 然后传入下一个节点，而不是全部传入
chain= r1 | RunnablePassthrough.assign(new_key=r2).pick(["new_key"])
res = chain.invoke(2)
print(res)

# 后备选项
r1 = RunnableLambda(func=test1)
r2 = RunnableLambda(func=lambda x: int(x) + 20)
chain = r1.with_fallbacks([r2])  # with_fallbacks是指定备选方案，即如果r1执行失败了，那么执行r2
res = chain.invoke("2")
print(res)


# 根据条件，动态的构建链
r1 = RunnableLambda(func=lambda x: x + 10)
r2 = RunnableLambda(func=lambda x: [x] * 2)
# 根据r1的输出结果判断是否要执行r2, 把判断本身看作一个节点
chain = r1 | RunnableLambda(lambda x: r2 if x > 12 else None)
# ai说这里更推荐使用上面一行，不要在r2后面加上invoke(x), 让框架自动执行
# chain = r1 | RunnableLambda(lambda x: r2.invoke(x) if x > 12 else None)
res = chain.invoke(5)
print(res)
res = chain.invoke(0)
print(res)


# 生命周期管理, 使用r1.with_listeners传入on_start, on_end, on_error三个回调
def test4(x: int) -> int:
    time.sleep(x)
    return x

def on_start_callback(run_obj: Run):
    """入参就是一个RunnableLambda节点，当节点开始执行时自动调用"""
    print(f"r1启动时间为: {run_obj.start_time}")


def on_end_callback(run_obj: Run):
    print(f"r1结束时间为: {run_obj.end_time}")


def on_error_callback(run_obj: Run):
    print(f"r1执行出错为: {run_obj.error}")


r1 = RunnableLambda(func=test4)
chain = r1.with_listeners(on_start=on_start_callback, on_end=on_end_callback, on_error=on_error_callback)
chain.invoke(2)

# 可以使用这种回调测试大模型的执行时间，llm.with_listeners(on_start=on_start_callback)
def test_llm_time():
    from agent.llm.llm import get_llm
    llm = get_llm("qwen3-max")
    llm.with_listeners(on_start=on_start_callback, on_end=on_end_callback, on_error=on_error_callback)

