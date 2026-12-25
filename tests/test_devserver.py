"""画面のサーバ: 開けるページが並ぶこと。アップロードの画面からの頼みに応え、ほかからの頼みは断ること。"""
import functools
import http.client
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from urllib.parse import quote

import pytest

from pipeline import uploads
from pipeline.video import ffmpeg
from web import devserver
from web.devserver import DevHandler, Server, pages


def _put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def test_the_list_shows_what_can_be_opened(tmp_path):
    assert pages(tmp_path) == []
    for name, date in (("fore", "2026-12-03"), ("old", "2026-10-18")):          # あとから作り直しても、撮った日の順に並ぶ
        _put(tmp_path / f"compare/{name}/set.json", {"title": "テニス フォアハンド", "student": "s01", "date": date, "view": "横", "one": "打球", "unit": "本",
                                                     "mine": {"clips": [{"id": "mine_1"}, {"id": "mine_2"}]}, "ref": {"label": "お手本A"}})
    _put(tmp_path / "lessons/s01/report.json", {"reports": [
        {"student": "s01", "domain_label": d, "view": "横", "after": {"date": "2026-12-03"}} for d in ("フォア", "バック")]})
    _put(tmp_path / "lessons/s02/report.json", {"reports": [
        {"student": "s02", "domain_label": "ゴルフ", "view": "正面", "after": {"date": "2026-12-24"}}]})
    out = pages(tmp_path)
    assert [p["href"] for p in out] == ["compare.html?set=fore", "compare.html?set=old", "report.html?student=s02&r=0",
                                       "report.html?student=s01&r=0", "report.html?student=s01&r=1"]
    assert out[0]["title"] == "テニス フォアハンド　お手本Aと並べる" and "2本" in out[0]["sub"]
    assert out[0]["thumb"] == "data/compare/fore/mine_1.jpg"


def test_a_page_without_a_reference_is_listed_as_the_players_own(tmp_path):
    for one, unit, n, words in (("打球", "本", 3, "本人の打球を並べる"), ("打球", "本", 1, "1本を見る"), ("投球", "球", 1, "1球を見る")):
        _put(tmp_path / "compare/own/set.json", {"title": "動き", "student": "s01", "date": "2026-12-03", "view": "横", "one": one, "unit": unit,
                                                 "mine": {"clips": [{"id": f"mine_{i + 1}"} for i in range(n)]}, "ref": None})
        (page,) = pages(tmp_path)
        assert page["title"] == f"動き　{words}" and f"{n}{unit}" in page["sub"]


def test_unfinished_videos_come_first_and_finished_ones_last(tmp_path):
    _put(tmp_path / "lessons/s01/report.json", {"reports": [
        {"student": "s01", "domain_label": "フォア", "view": "横", "after": {"date": "2026-12-03"}}]})
    job = {"id": "x", "name": "a.MOV", "running": None, "error": None, "state": "ready"}
    who = {"student": "s01", "date": "2026-12-03", "sport": "tennis"}
    out = pages(tmp_path, [job, {**job, **who, "state": "done"}, {**job, **who, "state": "found", "running": "build"}, {**job, **who, "error": "だめ"},
                           {**job, **who, "sport": "pitching", "running": "find"}])
    assert [p["group"] for p in out] == ["途中の動画"] * 4 + ["生徒に渡すレポート", "解析が済んだ動画"]
    assert [p["sub"] for p in out[:4]] == ["撮り方を選ぶところです", "生徒 s01　2026-12-03　3Dにして解析しています", "生徒 s01　2026-12-03　途中で止まりました",
                                           "生徒 s01　2026-12-03　投球を探しています"]
    assert out[0]["href"] == "upload.html?id=x" and out[0]["thumb"] == "uploads/x/poster.jpg"


# -- アップロードの画面からの頼み -------------------------------------------------------
@pytest.fixture
def ask(monkeypatch, tmp_path):
    """本物のサーバに聞く。(番号, 返事) を返す。"""
    for name in ("UPLOADS", "LESSONS", "PAGES", "OUTPUT"):
        monkeypatch.setattr(uploads, name, tmp_path / name.lower())
    monkeypatch.setattr(DevHandler, "log_message", lambda *a: None)
    monkeypatch.setattr(devserver, "WEB", tmp_path / "web")       # 手元の生徒のデータは読まない
    (tmp_path / "web").mkdir()                                    # 入れた動画は、配るフォルダの外にある
    server = Server(("127.0.0.1", 0), functools.partial(DevHandler, directory=str(tmp_path / "web")))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def ask(method, path, body=None, **headers):
        with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=20)) as c:
            c.request(method, path, body, {"Host": f"127.0.0.1:{port}", **{k.replace("_", "-"): v for k, v in headers.items()}})
            r = c.getresponse()
            data = r.read()
            return r.status, json.loads(data) if "json" in r.getheader("Content-Type", "") else data
    ask.home = f"http://127.0.0.1:{port}"
    yield ask
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="module")
def film(tmp_path_factory):
    out = tmp_path_factory.mktemp("film") / "film.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc=size=320x180:rate=30:duration=1", "-pix_fmt", "yuv420p", str(out))
    return out.read_bytes()


def test_no_file_is_refused_when_a_page_asks_for_many_at_once(ask):
    """ページを開くと、写真やプログラムを一斉に取りに来る。標準の設定では、一部が断られて欠けていた。"""
    with ThreadPoolExecutor(60) as pool:
        got = list(pool.map(lambda _: ask("GET", "/api/uploads/none")[0], range(120)))
    assert got == [404] * 120


def test_a_screen_closed_half_way_is_not_reported_as_trouble(capsys):
    server = Server(("127.0.0.1", 0), DevHandler, bind_and_activate=False)
    server.server_close()
    for error, reported in ((BrokenPipeError(), False), (ConnectionResetError(), False), (ValueError(), True)):
        try:
            raise error
        except Exception:
            server.handle_error(None, ("127.0.0.1", 1))
        assert ("Traceback" in capsys.readouterr().err) == reported


def test_a_video_can_be_sent_seen_and_removed(ask, film):
    code, job = ask("POST", "/api/uploads", film, X_Name=quote("練習 1.mp4"), Origin=ask.home)
    assert code == 200 and job["name"] == "練習 1.mp4" and job["state"] == "ready"
    at, folder = f"/uploads/{job['id']}", uploads.UPLOADS / job["id"]
    assert ask("GET", f"/api{at}")[1]["id"] == job["id"] and ask("GET", "/pages.json")[1][0]["title"] == "練習 1.mp4"
    assert ask("GET", f"{at}/poster.jpg") == (200, (folder / "poster.jpg").read_bytes())
    (folder / "clips/cards").mkdir(parents=True)
    for name in ("clips/01_forehand.mp4", "clips/cards/01.mp4"):
        (folder / name).write_bytes(b"0123456789")
        assert ask("GET", f"{at}/{name}", Range="bytes=2-4") == (206, b"234")
    code, said = ask("POST", f"/api{at}/build", b"{}")                              # まだ打球を探していない
    assert code == 400 and "始められません" in said["error"]
    assert ask("DELETE", f"/api{at}", Origin=ask.home) == (200, None)
    assert ask("GET", f"/api{at}")[0] == 404 and not folder.exists()


def test_what_the_screen_does_not_need_is_not_served(ask, film):
    _, job = ask("POST", "/api/uploads", film, X_Name="a.mp4")
    for name in ("job.json", "video.mp4", "lock", "log.txt", "clips/", "clips/../job.json", "..%2fjob.json", "poster.jpg/../job.json", ""):
        assert ask("GET", f"/uploads/{job['id']}/{name}")[0] == 404, name
    for path in ("/api/uploads/none", "/api/uploads/..", "/api/nothing", "/api/uploads"):
        assert ask("GET", path)[0] == 404, path


@pytest.mark.parametrize("headers", [{"Origin": "https://example.com"}, {"Origin": "null"}, {"Host": "example.com"}, {"Host": "127.0.0.1:1"}])
def test_other_sites_cannot_ask(ask, film, headers):
    """ほかのサイトを開いているブラウザからの頼みと、別の名前でこのサーバを指した頼み。"""
    for method, path in (("POST", "/api/uploads"), ("GET", "/api/options"), ("GET", "/pages.json"), ("GET", "/"), ("DELETE", "/api/uploads/x")):
        assert ask(method, path, film if method == "POST" else None, X_Name="a.mp4", **headers)[0] == 403
    assert not uploads.UPLOADS.exists()


def test_the_reason_reaches_the_screen_even_for_a_big_file(ask):
    code, said = ask("POST", "/api/uploads", bytes(5_000_000), X_Name="notes.txt")
    assert code == 400 and "MOV か MP4" in said["error"]
    code, said = ask("POST", "/api/uploads", bytes(5_000_000), X_Name="a.mov")
    assert code == 400 and "読めませんでした" in said["error"] and not list(uploads.UPLOADS.iterdir())
