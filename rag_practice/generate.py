import argparse
import time
from pathlib import Path

from openai import OpenAI

from .data import load_table, select_ids
from .models import GROQ_MODEL, GROQ_URL, QWEN_MODEL, QWEN_REVISION, VLLM_URL, chat, groq_client
from .storage import load_checkpoint, locked_output, write_json

MODES = ("groq-zero-shot", "qwen-zero-shot", "groq-rag")
SYSTEM_PROMPT = (
    "Ответь по-русски кратко и предметно. Если переданы справочные статьи, "
    "опирайся на их факты. Если сведений для ответа недостаточно, скажи об этом. "
    "Сохраняй точные суммы, даты, единицы измерения и условия."
)


def generate(args: argparse.Namespace) -> None:
    questions, question_sha = load_table(args.data_dir / "questions.json", ("question",))
    ids = select_ids(questions, args.limit)
    local = args.mode == "qwen-zero-shot"
    model = QWEN_MODEL if local else args.groq_model
    endpoint = VLLM_URL if local else GROQ_URL
    max_tokens = 256 if local else 1024
    config = {
        "mode": args.mode,
        "model": model,
        "endpoint": endpoint,
        "temperature": 0,
        "max_completion_tokens": max_tokens,
        "system_prompt": SYSTEM_PROMPT,
        "questions_sha256": question_sha,
        "prompt_version": 1,
    }
    if local:
        config["model_revision"] = QWEN_REVISION
    if args.mode == "groq-rag":
        from .retrieval import EMBEDDING_MODEL, EMBEDDING_REVISION, build_retriever

        articles, article_sha = load_table(args.data_dir / "articles.json", ("title", "text"))
        if not 1 <= args.top_k <= len(articles):
            raise ValueError(f"--top-k должен быть от 1 до {len(articles)}.")
        config.update(
            articles_sha256=article_sha,
            embedding_model=EMBEDDING_MODEL,
            embedding_revision=EMBEDDING_REVISION,
            top_k=args.top_k,
        )

    path = args.output_dir / f"{args.mode}.json"
    with locked_output(path):
        checkpoint = load_checkpoint(path, config)
        rows = checkpoint["rows"]
        pending_ids = [item_id for item_id in ids if item_id not in rows]
        if not pending_ids:
            print(f"{path} · {len(ids)}/{len(ids)} ответов уже сохранены.")
            return

        client = (
            OpenAI(base_url=endpoint, api_key="local-vllm", timeout=90, max_retries=2)
            if local else groq_client()
        )
        try:
            retriever = None
            if args.mode == "groq-rag":
                retriever = build_retriever(articles, args.top_k)
            for index, item_id in enumerate(pending_ids, start=len(ids) - len(pending_ids) + 1):
                question = questions[item_id]["question"]
                message = f"Вопрос: {question}"
                documents = retriever.invoke(question) if retriever is not None else []
                if documents:
                    context = "\n\n".join(document.page_content for document in documents)
                    message = f"Справочные статьи:\n{context}\n\n{message}"
                answer, finish_reason = chat(client, model, SYSTEM_PROMPT, message, max_tokens)
                if finish_reason not in ("stop", "length"):
                    raise RuntimeError(f"{item_id}: {model}: генерация остановилась ({finish_reason}).")
                rows[item_id] = {
                    "answer": answer,
                    "finish_reason": finish_reason,
                    "article_ids": [document.metadata["article_id"] for document in documents],
                }
                write_json(path, checkpoint)
                progress = f"{args.mode} · {index}/{len(ids)} · {item_id}"
                if finish_reason == "length":
                    progress += " · достигнут лимит токенов"
                print(progress, flush=True)
                if args.interval and index < len(ids):
                    time.sleep(args.interval)
        finally:
            client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Сгенерировать ответы на вопросы.")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--groq-model", default=GROQ_MODEL)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--interval", type=float, default=0, help="Секунды между запросами.")
    args = parser.parse_args()
    if args.interval < 0:
        parser.error("--interval должен быть неотрицательным.")
    try:
        generate(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
