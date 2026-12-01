import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import portalocker


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, encoding="utf-8", mode="w", delete=False) as file:
            temporary = Path(file.name)
            json.dump(data, file, ensure_ascii=False, indent=2)
            file.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def locked_output(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with portalocker.Lock(path.with_suffix(".lock"), timeout=0, fail_when_locked=True):
            yield
    except portalocker.exceptions.AlreadyLocked:
        raise ValueError(f"Файл {path} уже используется другим запуском.") from None


def load_checkpoint(path: Path, config: dict) -> dict:
    if path.exists():
        checkpoint = read_json(path)
        if checkpoint.get("config") != config:
            raise ValueError(
                f"Параметры {path} отличаются от текущих. Укажите другой каталог результатов."
            )
        return checkpoint
    return {"config": config, "rows": {}}
