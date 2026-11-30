import os

from openai import APIConnectionError, APIStatusError, OpenAI

GROQ_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "openai/gpt-oss-20b"
JUDGE_MODEL = "openai/gpt-oss-120b"
QWEN_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
QWEN_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
VLLM_URL = "http://127.0.0.1:8000/v1"


def groq_client() -> OpenAI:
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Добавьте GROQ_API_KEY в переменные среды или секреты Colab.")
    return OpenAI(api_key=api_key, base_url=GROQ_URL, timeout=90, max_retries=5)


def chat(
    client: OpenAI,
    model: str,
    system: str,
    message: str,
    max_tokens: int,
    *,
    response_format: dict | None = None,
) -> str:
    options = {}
    if model.startswith("openai/gpt-oss-"):
        options["reasoning_effort"] = "low"
    if response_format is not None:
        options["response_format"] = response_format
    try:
        result = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": message},
            ],
            temperature=0,
            max_completion_tokens=max_tokens,
            **options,
        )
    except APIStatusError as error:
        raise RuntimeError(
            f"{model}: HTTP {error.status_code}. Проверьте доступ к модели и лимиты API."
        ) from None
    except APIConnectionError:
        raise RuntimeError(f"{model}: нет соединения с {client.base_url}.") from None
    if not result.choices:
        raise RuntimeError(f"{model}: пустой список ответов.")
    choice = result.choices[0]
    content = (choice.message.content or "").strip()
    if not content or choice.finish_reason != "stop":
        raise RuntimeError(f"{model}: ответ не завершён ({choice.finish_reason}).")
    return content
