from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.outputs import ChatResult, ChatGeneration
from openai import OpenAI


class BaiLianCustomChatModel(BaseChatModel):
    api_key: str
    model: str
    base_url: str
    enable_thinking: bool = True
    temperature: float = 0.5
    max_tokens: int = 1024

    @property
    def _llm_type(self) -> str:
        return f'bailian_chat_{self.model}'

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        openai_messages = []
        for message in messages:
            if isinstance(message, HumanMessage):
                openai_messages.append({'role': 'user', 'content': message.content})
            elif isinstance(message, AIMessage):
                openai_messages.append({'role': 'assistant', 'content': message.content})
            elif isinstance(message, SystemMessage):
                openai_messages.append({'role': 'system', 'content': message.content})

        client = OpenAI(api_key=self.api_key,
                        base_url=self.base_url)
        call_params = {
            'model': self.model,
            'messages': openai_messages,
            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
        }

        try:
            completions = client.chat.completions.create(**call_params)
            rc = None
            if completions.choices and completions.choices[0].message.content:
                c = completions.choices[0]
                if getattr(c.message, 'model_extra'):
                    if 'reasoning_content' in c.message.model_extra:
                        rc = c.message.model_extra['reasoning_content']

            aimessage = AIMessage(content=completions.choices[0].message.content,
                                  model=self.model,
                                  reasoning_content=rc,
                                  usage=getattr(completions, 'usage', {})
                                )
            return ChatResult(generations=[ChatGeneration(message=aimessage)])
        except Exception as e:
            raise e
