from langchain.agents import create_agent
from agent.llm.llm import get_llm


def send_email(to: str, subject: str, body: str) -> str:
    """发送邮件"""
    email = {
        'to': to,
        'subject': subject,
        'body': body
    }
    print( email)
    return f'{email}已发送'


agent = create_agent(
    model=get_llm(),
    tools=[send_email],
    system_prompt='你是一个邮件助手，请使用send_email发送邮件'
)


