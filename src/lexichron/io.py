from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def file_hash(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def flatten_summary(value: Any) -> str | None:
    if isinstance(value, str):
        text = value.strip()
    elif isinstance(value, list):
        text = " ".join(str(item) for item in value).strip()
    elif isinstance(value, dict):
        text = " ".join(str(item) for item in value.values()).strip()
    elif value is None:
        text = ""
    else:
        text = str(value).strip()
    return text or None


def _try_repair_json_array(raw: str) -> list[dict] | None:
    try:
        text = raw.strip()
        if not (text.startswith("[") and text.endswith("]")):
            return None
        parts = text.split('"')
        for i in range(0, len(parts), 2):
            parts[i] = parts[i].replace("}{", "},{").replace(",]", "]")
        repaired = '"'.join(parts)
        data = json.loads(repaired)
        return data if isinstance(data, list) else None
    except Exception:
        return None


def load_clinical_notes(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8-sig")
    data: list[dict] | None = None

    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            data = parsed
    except json.JSONDecodeError:
        data = _try_repair_json_array(raw)

    if data is None:
        data = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                data.append(item)

    notes: list[str] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        text = flatten_summary(item.get("summary", item))
        if text:
            notes.append(text)
    return notes
