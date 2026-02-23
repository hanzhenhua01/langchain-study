from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_openai import ChatOpenAI
from agent.utils.env_utils import QWen_API_KEY, QWen_Base_URL, DeepSeek_Base_URL, DeepSeek_API_KEY

limiter = InMemoryRateLimiter(
    requests_per_second=1,
    check_every_n_seconds=1,
    max_bucket_size=10,
)


model_url_and_api_key = {
    "qwen3-max": (QWen_Base_URL, QWen_API_KEY),
    "deepseek": (DeepSeek_Base_URL, DeepSeek_API_KEY),
}

llm_dict = {}

def get_llm(model: str = "qwen3-max",
            temperature: float = 1.3,
            rate_limiter: InMemoryRateLimiter = limiter) -> ChatOpenAI:
    global llm_dict
    if not model in llm_dict:
        if model in model_url_and_api_key:
            base_url, api_key = model_url_and_api_key[model]
        else:
            raise ValueError(f'Unsupported model: {model}')
        __llm = ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            rate_limiter=rate_limiter,
        )
        llm_dict[model] = __llm
    return llm_dict[model]

