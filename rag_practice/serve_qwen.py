import os
import sys

from .models import QWEN_MODEL, QWEN_REVISION


def main() -> None:
    os.environ.setdefault("VLLM_USE_V1", "0")  # V0 поддерживает T4.
    os.execv(
        sys.executable,
        [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", QWEN_MODEL,
            "--revision", QWEN_REVISION,
            "--host", "127.0.0.1",
            "--port", "8000",
            "--dtype", "half",
            "--max-model-len", "2048",
            "--max-num-seqs", "4",
            "--gpu-memory-utilization", "0.8",
            "--enforce-eager",
        ],
    )


if __name__ == "__main__":
    main()
