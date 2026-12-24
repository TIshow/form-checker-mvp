#!/usr/bin/env python3
"""web/ を配信する開発用サーバ。開けるページの一覧 + キャッシュ無効 + Range 対応。

    python web/devserver.py        # → http://127.0.0.1:8123 に、開けるページの一覧が出る

## キャッシュを無効にする理由

標準の http.server はキャッシュ制御を返さないため、ブラウザが古い compare.js や
avatar.js を掴んだままになり「直したのに変わらない」という誤解を生む。

## Range に対応する理由

標準の SimpleHTTPRequestHandler は **Range リクエストを実装していない**。
動画は全体を先頭から流すことしかできず、**シークが黙って無視される**。
`video.currentTime = 2.58` を書いても 0 のまま、エラーも `seeking` も出ない。

clip.html は「3D骨格のフレーム番号から動画の時刻を決める」作りなので、
これが無いと**動画だけが常に先頭のまま**になる。実際それで、リリースの
フレームを表示しているのに動画はセットポジションを映していた。
"""
from __future__ import annotations

import functools
import http.server
import json
import os
import pathlib
import re

WEB = pathlib.Path(__file__).parent
RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


def pages(data: pathlib.Path) -> list[dict]:
    """いま開けるページ（index.html が並べる）。data/ に書き出されたものから作る。レッスンは、撮った日の新しいものが先。"""
    def found(pattern: str) -> list[tuple[pathlib.Path, dict]]:
        files = sorted(data.glob(pattern), key=lambda p: -p.stat().st_mtime)
        return [(p, json.loads(p.read_text(encoding="utf-8"))) for p in files]

    out = []
    for p, s in sorted(found("compare/*/set.json"), key=lambda x: x[1]["date"], reverse=True):
        out.append({"group": "お手本と並べる", "title": f"{s['title']}　{s['ref']['label']}と並べる", "href": f"compare.html?set={p.parent.name}",
                    "sub": f"生徒 {s['student']}　{s['date']}　{len(s['mine']['clips'])}本　{s['view']}から",
                    "thumb": f"data/compare/{p.parent.name}/{s['mine']['clips'][0]['id']}.jpg"})
    if (data / "mine.json").exists() and (data / "reference.json").exists():
        out.append({"group": "お手本と並べる", "title": "テニス サーブ　2本を並べる", "href": "compare.html", "sub": "骨格とアバター。映像はなし"})
    reports = [(p.parent.name, i, r) for p, d in found("lessons/*/report.json") for i, r in enumerate(d["reports"])]
    reports.sort(key=lambda x: x[2]["after"]["date"], reverse=True)
    for student, i, r in sorted(reports, key=lambda x: bool(x[2].get("demo"))):         # 見本は後ろ
        out.append({"group": "生徒に渡すレポート", "title": r["domain_label"] + ("（見本）" if r.get("demo") else ""),
                    "href": f"report.html?student={student}&r={i}",
                    "sub": f"生徒 {r['student']}　{r['after']['date']}　{r['view']}から"})
    for p, c in found("clip.json") + found("*/clip.json"):
        name = "" if p.parent == data else f"?clip={p.parent.name}"
        out.append({"group": "1本を詳しく見る", "title": c["label"], "href": f"clip.html{name}", "sub": c["domain_label"]})
    for _, s in found("session.json"):
        out.append({"group": "たくさん打った日のまとめ", "title": s["label"], "href": "session.html", "sub": f"サーブ {len(s['serves'])}本"})
    return out


class DevHandler(http.server.SimpleHTTPRequestHandler):
    """一覧を作り、キャッシュを返さず、単一レンジの Range リクエストに応える。"""

    def do_GET(self):
        if self.path != "/pages.json":
            return super().do_GET()
        body = json.dumps(pages(WEB / "data"), ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store, must-revalidate")
        super().end_headers()

    def send_head(self):
        rng = self.headers.get("Range")
        if not rng:
            # Accept-Ranges は下の send_response で 200 のときに足している。
            # これが無いと、ブラウザによってはシークを試みることすらしない。
            return super().send_head()

        path = self.translate_path(self.path)
        if os.path.isdir(path):
            return super().send_head()
        try:
            f = open(path, "rb")
        except OSError:
            self.send_error(404, "File not found")
            return None

        size = os.fstat(f.fileno()).st_size
        m = RANGE_RE.fullmatch(rng.strip())
        if not m:
            f.close()
            self.send_error(400, "Bad Range")
            return None

        start_s, end_s = m.group(1), m.group(2)
        if start_s:
            start = int(start_s)
            end = int(end_s) if end_s else size - 1
        else:
            # "bytes=-500" は末尾 500 バイト
            if not end_s:
                f.close()
                self.send_error(400, "Bad Range")
                return None
            start = max(0, size - int(end_s))
            end = size - 1
        end = min(end, size - 1)
        if start > end or start >= size:
            f.close()
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None

        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        f.seek(start)
        return _Slice(f, end - start + 1)

    def send_response(self, code, message=None):
        super().send_response(code, message)
        if code == 200:
            self.send_header("Accept-Ranges", "bytes")


class _Slice:
    """copyfile に渡す、指定バイト数だけ読める読み出し口。"""

    def __init__(self, fp, remaining: int):
        self.fp, self.remaining = fp, remaining

    def read(self, n=-1):
        if self.remaining <= 0:
            return b""
        if n is None or n < 0:
            n = self.remaining
        data = self.fp.read(min(n, self.remaining))
        self.remaining -= len(data)
        return data

    def close(self):
        self.fp.close()


if __name__ == "__main__":
    handler = functools.partial(DevHandler, directory=str(WEB))
    print("http://127.0.0.1:8123 （キャッシュ無効 / Range 対応）  Ctrl-C で停止")
    http.server.ThreadingHTTPServer(("127.0.0.1", 8123), handler).serve_forever()
