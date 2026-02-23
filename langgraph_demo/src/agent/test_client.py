import asyncio
from langgraph_sdk import get_client

client = get_client(url="http://localhost:2024")

async def main():
    async for message in client.runs.stream(
        None,
        "agent",
        input={
            "messages": [
                {
                    "role": "user",
                    "content": "What is langgraph?"
                 }]
            },
        stream_mode="messages"
        # 这里如果不传stream_mode时，它就不是流式，一个消息里面把content全部返回了
        # stream_mode="messages"时，它每次都会把前面的消息累计, 它的type是ai
        # stream_mode="message-tuple"时，它就是一个token, 一个token输出的, 没有累计前面的结果, 它的type是AIMessageChunk
        ):
        if isinstance(message.data, list) and message.data[0].get('type') in('AIMessageChunk', 'ai'):
            print(message.data[0].get('content'))


# 这个输入格式是langchain规定的，它的message可以输入dict, 但必须有role和content两个key,
# 外层的messages key也是强制要求的，这个不传也会报错
# 'message': "Message dict must contain 'role' and 'content' keys, 这是不传的报错

# 输出他的入参要求
# from agent.graph import graph
# print(graph.input_schema.schema())
if __name__ == "__main__":
    asyncio.run(main())
