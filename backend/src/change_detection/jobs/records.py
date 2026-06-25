from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Union


def _to_jsonable(record: Any) -> Any:
    if is_dataclass(record):
        record = asdict(record)
    if isinstance(record, dict):
        return {key: _to_jsonable(value) for key, value in record.items()}
    if isinstance(record, list):
        return [_to_jsonable(value) for value in record]
    if isinstance(record, Path):
        return str(record)
    return record


def write_json(path: Union[str, Path], payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(_to_jsonable(payload), handle, ensure_ascii=False, indent=2)
    return target


def append_jsonl(path: Union[str, Path], payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_to_jsonable(payload), ensure_ascii=False) + "\n")
    return target
