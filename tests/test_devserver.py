"""開発用サーバの一覧: 書き出されたデータだけから、開けるページが並ぶこと。"""
import json

from web.devserver import pages


def _put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def test_the_list_shows_what_can_be_opened(tmp_path):
    assert pages(tmp_path) == []
    for name, date in (("fore", "2026-12-03"), ("old", "2026-10-18")):          # あとから作り直しても、撮った日の順に並ぶ
        _put(tmp_path / f"compare/{name}/set.json", {"title": "テニス フォアハンド", "student": "s01", "date": date, "view": "横",
                                                     "mine": {"clips": [{"id": "mine_1"}, {"id": "mine_2"}]}, "ref": {"label": "お手本A"}})
    _put(tmp_path / "lessons/s01/report.json", {"reports": [
        {"student": "s01", "domain_label": d, "view": "横", "after": {"date": "2026-12-03"}} for d in ("フォア", "バック")]})
    _put(tmp_path / "lessons/demo/report.json", {"reports": [
        {"student": "demo", "domain_label": "ゴルフ", "view": "正面", "after": {"date": "2026-12-24"}, "demo": True}]})
    _put(tmp_path / "clip.json", {"label": "投球", "domain_label": "野球 投球"})
    _put(tmp_path / "opera/clip.json", {"label": "発声", "domain_label": "オペラ"})
    _put(tmp_path / "session.json", {"label": "8月の練習", "serves": [{}, {}, {}]})
    out = pages(tmp_path)
    assert [p["href"] for p in out] == ["compare.html?set=fore", "compare.html?set=old", "report.html?student=s01&r=0",
                                       "report.html?student=s01&r=1", "report.html?student=demo&r=0",
                                       "clip.html", "clip.html?clip=opera", "session.html"]
    assert out[4]["title"] == "ゴルフ（見本）"                                 # 見本は、日付が新しくても後ろ
    assert out[0]["title"] == "テニス フォアハンド　お手本Aと並べる" and "2本" in out[0]["sub"]
    assert out[0]["thumb"] == "data/compare/fore/mine_1.jpg"
