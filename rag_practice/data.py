import hashlib
import json
from pathlib import Path


def load_table(path: Path, fields: tuple[str, ...]) -> tuple[dict[str, dict], str]:
    content = path.read_bytes()
    rows = json.loads(content)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: ожидался непустой список записей.")

    indexed = {}
    for number, row in enumerate(rows, start=1):
        if not isinstance(row, dict) or any(
            not isinstance(row.get(field), str) or not row[field].strip()
            for field in ("id", *fields)
        ):
            raise ValueError(f"{path}: неверные поля в записи {number}.")
        item_id = row["id"]
        if item_id in indexed:
            raise ValueError(f"{path}: повторный id {item_id!r}.")
        indexed[item_id] = row
    return indexed, hashlib.sha256(content).hexdigest()


def select_ids(questions: dict[str, dict], limit: int | None) -> list[str]:
    if limit is not None and not 1 <= limit <= len(questions):
        raise ValueError(f"--limit должен быть от 1 до {len(questions)}.")
    return list(questions)[:limit]
