#!/usr/bin/env python3
"""web/ を配信するサーバ。開けるページの一覧と、アップロードの画面からの頼み（/api/）に応える。

    python web/devserver.py        # → http://127.0.0.1:8123 に、開けるページの一覧が出る

## この Mac の中からだけ使える

生徒の映像を扱うので、外からはつながらない（127.0.0.1）。ほかのサイトを開いている同じブラウザから、
こっそり頼まれることも防ぐ（`parse_request`）。中身の仕事は `pipeline/uploads.py` にある。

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
import sys
import traceback
from urllib.parse import unquote, urlsplit

WEB = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(WEB.parent))

from pipeline import uploads  # noqa: E402

RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")
API = re.compile(r"/api/uploads(?:/([\w-]+)(?:/(find|build|stop))?)?")
#: 入れた動画のフォルダのうち、画面に見せてよいもの
SHOWN = re.compile(r"/uploads/([\w-]+/(?:poster\.jpg|clips/(?:cards/)?\w+\.mp4))")


def _upload(job: dict) -> dict:
    """入れた動画の、一覧での見せ方。"""
    now = {"find": "打球を探しています", "build": "3Dにして解析しています"}.get(job["running"]) or ("途中で止まりました" if job["error"] else
          {"ready": "撮り方を選ぶところです", "found": "打球を選ぶところです", "done": "打球を選び直せます"}[job["state"]])
    who = f"生徒 {job['student']}　{job['date']}　" if "student" in job else ""
    return {"group": "解析が済んだ動画" if job["state"] == "done" and not job["running"] else "途中の動画", "title": job["name"], "sub": who + now,
            "href": f"upload.html?id={job['id']}", "thumb": f"uploads/{job['id']}/poster.jpg"}


def pages(data: pathlib.Path, jobs: list[dict] = ()) -> list[dict]:
    """いま開けるページ（index.html が並べる）。data/ に書き出されたものと、入れた動画から作る。レッスンは、撮った日の新しいものが先。"""
    def found(pattern: str) -> list[tuple[pathlib.Path, dict]]:
        files = sorted(data.glob(pattern), key=lambda p: -p.stat().st_mtime)
        return [(p, json.loads(p.read_text(encoding="utf-8"))) for p in files]

    films = [_upload(j) for j in jobs]
    out = [f for f in films if f["group"] == "途中の動画"]
    for p, s in sorted(found("compare/*/set.json"), key=lambda x: x[1]["date"], reverse=True):
        what = f"{s['ref']['label']}と並べる" if s["ref"] else "本人の打球を並べる" if len(s["mine"]["clips"]) > 1 else "1本を見る"
        out.append({"group": "見比べる", "title": f"{s['title']}　{what}",
                    "href": f"compare.html?set={p.parent.name}",
                    "sub": f"生徒 {s['student']}　{s['date']}　{len(s['mine']['clips'])}本　{s['view']}から",
                    "thumb": f"data/compare/{p.parent.name}/{s['mine']['clips'][0]['id']}.jpg"})
    if (data / "mine.json").exists() and (data / "reference.json").exists():
        out.append({"group": "見比べる", "title": "テニス サーブ　2本を並べる", "href": "compare.html", "sub": "骨格とアバター。映像はなし"})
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
    return out + [f for f in films if f not in out]


class DevHandler(http.server.SimpleHTTPRequestHandler):
    """一覧と /api/ に応え、キャッシュを返さず、単一レンジの Range リクエストに応える。"""

    def parse_request(self):
        """この画面からの頼みだけを通す。ほかのサイトから書き込ませない（Origin）。別の名前でこのサーバを開いて読ませない（Host）。"""
        if not super().parse_request():
            return False
        host, port = self.headers.get("Host", ""), self.server.server_address[1]
        ours = host in (f"127.0.0.1:{port}", f"localhost:{port}") and self.headers.get("Origin", f"http://{host}") == f"http://{host}"
        if not ours:
            self.send_error(403)
        return ours

    def do_GET(self):
        if self.path == "/pages.json":
            self._reply(lambda: pages(WEB / "data", uploads.listing()))
        elif self.path == "/api/options":
            self._reply(uploads.choices)
        elif self.path.startswith("/api/"):
            self._reply(self._asked)
        else:
            super().do_GET()

    def do_POST(self):
        self._reply(self._asked)

    do_DELETE = do_POST

    def _asked(self):
        """/api/uploads への頼みを、pipeline/uploads.py に渡す。"""
        m = API.fullmatch(self.path)
        name, act = m.groups() if m else (None, None)
        if m and self.command == "POST" and not name:
            size = int(self.headers.get("Content-Length") or 0)
            film = _Slice(self.rfile, size)
            try:
                return uploads.create(unquote(self.headers.get("X-Name", "")), film, size)
            finally:                                # 断るときも最後まで受け取る。途中で切ると、断った理由が画面に届かない
                while film.read(1 << 20):
                    pass
        if self.command == "POST" and act == "stop":
            return uploads.stop(name)
        if self.command == "POST" and act:
            return uploads.start(name, act, json.loads(self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 1 << 16)) or b"{}"))
        if self.command == "DELETE" and name and not act:
            return uploads.remove(name)
        if self.command == "GET" and name and not act:
            return uploads.look(name)
        raise uploads.Missing("このページはありません")

    def _reply(self, work) -> None:
        try:
            code, res = 200, work()
        except SystemExit as e:                     # 使う人に伝える断り。pipeline/ は、どこでもこの形で止まる
            code, res = 404 if isinstance(e, uploads.Missing) else 400, {"error": str(e)}
        except ConnectionError:                     # 送っている途中で画面が閉じられた
            return
        except Exception as e:
            traceback.print_exc()
            code, res = 500, {"error": f"うまくいきませんでした（{type(e).__name__}）"}
        body = json.dumps(res, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def translate_path(self, path):
        film = SHOWN.fullmatch(urlsplit(path).path)
        return str(uploads.UPLOADS / film[1]) if film else super().translate_path(path)

    def log_request(self, code="-", size="-"):
        if int(code) >= 400:                         # 画面は1秒おきに様子を聞きに来る。残すのは、うまくいかなかったものだけ
            super().log_request(code, size)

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
