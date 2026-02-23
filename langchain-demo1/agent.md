安装langgraph-cli，他是本地智能体服务器，可以使用langgraph dev启动智能体
必须配置LANGSMITH_API_KEY这个环境变量才能使用本地服务器
langgraph dev要在langgraph.json目录下执行，在这个json文件中配置智能体的文件路径和变量名
{
"dependencies": ["."],
  "graphs": {
    "agent": "./src/agent/my_agent.py:agent"
  },
  "env": ".env"
}
在langgraph.json中的graphs, agent里面要指明agent所在的文件路径:变量名


工具定义方法
1.继承BaseTool
2.使用@tool装饰器
3.使用mcp远程工具

工具定义：
1.name str: 工具名称
2.description str: 工具描述
3.args_schema: Pydantic.BaseModel: 工具参数定义，使用pydantic定义参数类型, 可选但推荐
4.return_direct: bool 默认为False: 仅与代理相关，在调用给定工具后，代理将停止并将结果直接返回给用户


创建langgraph项目
langgraph new path/project_name --template=langgraph-template   即langgraph new 项目路径/名称 --template=模板
可以不加--template, 它会默认让你选择， Simple chatbot, ReactAgent, Memory Agent等模板
之后会在path下创建一个project_name的项目，里面会根据选择的模板生成代码

langgraph dev 启动后有三个输出
- 🚀 API: http://127.0.0.1:2024  # rest风格的api地址
- 🎨 Studio UI: https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024  # 前端smith界面
- 📚 API Docs: http://127.0.0.1:2024/docs  # 接口文档

Configurable:
配置适用于不可变数据，如用户元数据和API密钥，在整个运行时不会被修改
比如agent.invoke({"messages": [{"role": "user", "content": "xxx"}]}, config={"configurable": {"key1": "value1", "key2": "value2"}})
之前也用过config={"configurable": {"session_id": "xxx"}}, config的第一层key是固定的configurable, 
第二层configurable是一个字典，其中的key和value都是自己定义的

之前的history查询，它是固定的key: session_id, RunnableWithHistory从config里面拿到config["configurable"]["session_id"]然后传入get_history
这个是硬编码的，而不是通过反射拿到参数名



AgentState:
在运行期间充当Agent的记忆，可以短期存储，也可以长期存储，他保存可在执行期间变化的动态数据，例如从工具或llm输出派生的值
智能体中有一个AgentState类，工作流中有一个State类，它们的作用是类似的，存储执行期间的动态数据

记忆化存储
短期存储：使agent能够跟踪多轮对话，也叫线程级别存储
1.必须在创建代理时提供checkpointer, checkpointer可以实现代理状态的持久性
2.在运行代理时配置中提供thread_id, thread_id是会话的唯一标识符
3.即多轮对话中的所有历史记录都是存在短期存储里面的

长期存储：跨线程存储，跨会话存储，比如deepseek中有多个会话，每个会话名字不一样，这就是长期存储
而短期存储是一个会话里面的所有上下文记录
agentState是存储连续的多轮对话
