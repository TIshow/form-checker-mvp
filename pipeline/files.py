"""記録とページのデータの置き場所と、JSON の書き方。"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
#: レッスンの記録。生徒の身体の記録なので、git に入れない
LESSONS = ROOT / "lessons"
#: 画面（web/）が読むデータ。動画が入るので、git に入れない
PAGES = ROOT / "web" / "data"
#: アップロードの画面から入れた動画と、切り出した打球。生徒の映像なので、git に入れない
UPLOADS = ROOT / "uploads"
#: レッスン以外の復元。お手本もここにある（`side_by_side.references`）
OUTPUT = ROOT / "output"


def digest(path: Path) -> str:
    """ファイルの中身から作る印。1バイトでも違えば、別のものになる。"""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def clean(obj) -> tuple[object, list[str]]:
    """NaN と Inf を null に置き換え、(整えた値, 置き換えた場所) を返す。

    測れなかった数字は NaN で表すので、日常的に出る。Python はそれを `NaN` と書くが、JSON には無い書き方なので、
    ブラウザが読めずに落ちる。画面は null を「測定できません」と出す。
    """
    found: list[str] = []

    def walk(o, path: str):
        if isinstance(o, dict):
            return {k: walk(v, f"{path}.{k}" if path else str(k)) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [walk(v, f"{path}[{i}]") for i, v in enumerate(o)]
        if isinstance(o, float) and not math.isfinite(o):
            found.append(path or "(root)")
            return None
        return o

    return walk(obj, ""), found


def write_json(path: Path, obj, indent: int | None = None) -> list[str]:
    """画面が読める JSON を書き、数字が無くて null にした場所を返す。

    別名で書いてから入れ替えるので、書きかけを読まれることはない。
    """
    tidy, found = clean(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.part")
    part.write_text(json.dumps(tidy, ensure_ascii=False, allow_nan=False, indent=indent) + "\n", encoding="utf-8")
    os.replace(part, path)
    return found
