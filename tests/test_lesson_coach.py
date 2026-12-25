"""AIレポート: 材料に無い数字や研究を載せないこと、数字が変わったら前の文章を載せないこと。"""
import copy
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import domains
from analysis import lesson_coach as L
from analysis import progress as P
from domains.tennis_forehand_evidence import EVIDENCE, PAPERS
from pipeline import records, report
from tests.synth import synth_pitch, synth_stroke

DAY, WHERE = "2026-12-03", ("tennis_forehand", "side")


def _record(tmp_path, seed=0, day=DAY, n=5, **kw):
    rng, files, known = np.random.default_rng(seed), [], []
    for i in range(n):
        J, T = synth_stroke(camera="side_right", **kw)
        f = tmp_path / f"{day}_{seed}_{i}" / "s3_joints.npy"
        f.parent.mkdir(exist_ok=True)
        np.save(f, J + [0, 0, 6] + rng.normal(0, 0.002, J.shape))
        files.append(f)
        known.append({"contact": T["contact"]})
    return records.add("s01", day, "side", 60.0, files, WHERE[0], store=tmp_path / "store", known=known, redo=True)


@pytest.fixture
def material(tmp_path):
    ses = _record(tmp_path)
    return L.Material(ses, P.table(ses), EVIDENCE, PAPERS, about="初級者")


def _answer(m, ref=False):
    ahead = next(r for r in m.rows if r["key"] == "contact_ahead_cm")["mine"]
    see = [{"stroke": 2, "phase": "contact"}]
    point = {"title": "肩が回っている", "text": "5本とも、よく回っています。", "evidence": "none", "see": []}
    return {"summary": "よく打てています。", "main": {"title": "近づいて打つ", "text": f"2本目は、腰から{ahead[1]:.0f}cm前です。",
                                               "why": "打つ場所がそろうからです。", "evidence": "TF-B1", "see": see},
            "strengths": [point], "next": "同じ場所から10球撮ります。",
            "practice": [{"title": "続けて打つ", "aim": "感覚をつかみます。", "steps": ["3m先から投げます。"], "amount": "10球を3回",
                          "check": "10球のうち8球で、まっすぐ立てる", "evidence": "TF-B2"}],
            **({"compared": [{**point, "title": "似ている"}]} if ref else {})}


class _Client:
    """anthropic の代わり。用意した答えを順に返し、受け取ったものを残す。"""
    def __init__(self, *answers, stop="end_turn"):
        self.sent, answers = [], list(answers)

        def create(**kw):
            self.sent.append(kw)
            a = answers.pop(0)
            return SimpleNamespace(stop_reason=stop, model="answered-by", content=[
                SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=a if isinstance(a, str) else json.dumps(a))])
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=create))


def _changed(answer, path, value):
    a = copy.deepcopy(answer)
    at = a
    for k in path[:-1]:
        at = at[k]
    at[path[-1]] = value
    return a


def test_a_good_answer_gets_its_sources_and_a_stamp(material):
    client = _Client(_answer(material))
    out = L.run(material, client)
    assert len(client.sent) == 1 and out["generated_by"] == "answered-by" and out["reference"] is None
    assert [s["id"] for s in out["sources"]] == ["TF-B1", "TF-B2"] and all(s["url"].startswith("https://") for s in out["sources"])
    assert L.fits(out, material.rows)


@pytest.mark.parametrize("path, value, why", [
    (("main", "text"), "手本は77cmです。", "77"),                          # 材料に無い数字
    (("main", "text"), "手本は７７cmです。", "77"),                        # 全角でも
    (("summary",), "平均より13.7cm前です。", "13.7"),
    (("practice", 0, "check"), "腰から99cm前で打てる", "99"),               # 目安に、覚えていた基準値を使う
    (("next",), "88〜99cmなら良くなっています。", "88、99"),
    (("main", "evidence"), "TF-C1", "選べません"),                          # 裏づけにならない通説
    (("main", "evidence"), "TF-B99", "選べません"),
    (("main", "see"), [{"stroke": 6, "phase": "contact"}], "選べません"),   # 無い打球
    (("main", "see"), [{"stroke": 1, "phase": "trophy"}], "選べません"),
    (("strengths",), [], "空です"),
    (("summary",), " ", "空です"),
    (("main",), "だめ", "型が違います"),
    (("extra",), "x", "余分です"),
    (("compared",), [], "余分です"),                                        # お手本が無いのに、比べた話をする
])
def test_an_answer_beyond_the_material_is_refused(material, path, value, why):
    bad = _changed(_answer(material), path, value)
    assert any(why in p for p in L.problems(material, bad))
    with pytest.raises(ValueError, match="載せられません"):
        L.finish(material, bad, "x", "session")


def test_a_refused_answer_is_rewritten_once_with_the_reason(material):
    good = _answer(material)
    bad = _changed(good, ("main", "text"), "手本は77cmです。")
    client = _Client(bad, good)
    assert L.run(material, client)["main"] == good["main"]
    assert "材料に無い数字 77" in client.sent[1]["messages"][0]["content"]
    client = _Client(bad, bad, good)
    with pytest.raises(ValueError, match="77"):
        L.run(material, client)
    assert len(client.sent) == 2


@pytest.mark.parametrize("stop", ["refusal", "max_tokens", "schema_enforcement_failed"])
def test_an_unfinished_answer_is_not_used(material, stop):
    with pytest.raises(ValueError, match=stop):
        L.run(material, _Client(_answer(material), stop=stop))


def test_the_student_is_not_named_to_the_ai(material):
    client = _Client(_answer(material))
    L.run(material, client)
    sent = json.dumps(client.sent[0], ensure_ascii=False, default=str)
    assert "初級者" in sent and not any(w in sent for w in ("s01", DAY, "s3_joints", "swing_0"))


def test_a_reference_adds_a_column_and_a_section(material):
    rows = [{**r, "ref": r["mine"][0]} for r in material.rows]
    m = L.Material(material.session, rows, EVIDENCE, PAPERS, "お手本A")
    assert "お手本A |" in L.prompt(m) and any("compared がありません" in p for p in L.problems(m, _answer(m)))
    out = L.finish(m, _answer(m, ref=True), "x", "session")
    assert L.fits(out, rows) and L.fits(out, material.rows)             # 生徒の数字だけの表でも、同じ文章だと分かる
    assert not L.fits(out, [{**r, "ref": 1.0} for r in rows])           # お手本を替えたら、前の文章は使わない
    said = "反対側から撮った映像"
    assert said not in L.prompt(m) and said in L.prompt(replace(m, ref_turned=True))


def test_the_first_lesson_and_later_changes_are_told_as_measured(tmp_path, material):
    assert "今回が最初" in L.prompt(material)
    later = _record(tmp_path, 1, "2026-12-10", turn_deg=60.0)
    text = L.prompt(L.Material(later, P.table(later), EVIDENCE, PAPERS, change=P.compare(material.session, later)))
    turn = next(line for line in text.splitlines() if line.startswith("- ") and "肩の回転: 平均" in line)
    assert "ばらつきを超えて減った" in turn
    assert any("普段のばらつきの範囲内" in line for line in text.splitlines())


def test_a_pitch_is_told_in_its_own_words_with_its_own_papers(tmp_path):
    files = [tmp_path / f"pitch_{i}" / "s3_joints.npy" for i in range(2)]
    for i, f in enumerate(files):
        f.parent.mkdir()
        np.save(f, synth_pitch(fps=60.0)[0] + [0, 0, 6 + i])
    ses = records.add("p01", DAY, "side", 60.0, files, "baseball_pitch", store=tmp_path / "store")
    m = L.Material(ses, P.table(ses), *domains.evidence("baseball_pitch"))
    text = L.prompt(m)
    assert "野球 投球、2球。横から撮影。投げる腕は右" in text and "| 1球目 | 2球目 |" in text and "release=リリース" in text
    assert not any(word in text for word in ("打球", "打点", "打つ", "ラケット", "ネット"))
    assert m.proven and all(i.startswith("BP-B") for i in m.proven)
    see = L.schema(m)["properties"]["main"]["properties"]["see"]["items"]["properties"]
    assert see["stroke"]["enum"] == [1, 2] and see["phase"]["enum"] == ["lift", "foot_contact", "release"]

    one = {**ses, "swings": ses["swings"][:1]}
    assert "| 2球目 | 平均 | 最小〜最大 |" in text and "平均 |" not in L.prompt(replace(m, session=one, rows=P.table(one)))


# -- 生徒に渡すレポートに載せる --------------------------------------------------------
def test_the_report_drops_a_text_written_for_other_numbers(tmp_path, material, capsys):
    store = tmp_path / "store"
    folder = store / "s01" / DAY / "-".join(WHERE)
    m = L.Material(material.session, [{**r, "ref": r["mine"][0]} for r in material.rows], EVIDENCE, PAPERS, "お手本A")
    (folder / "coach.json").write_text(json.dumps(L.finish(m, _answer(m, ref=True), "x", "session")))

    (rep,) = report.build_reports("s01", store=store)
    assert rep["coach"]["main"]["title"] == "近づいて打つ"
    assert not {"compared", "reference"} & set(rep["coach"]) and "お手本A" not in json.dumps(rep, ensure_ascii=False)
    (scene,) = rep["coach"]["scenes"]
    ahead = next(r for r in m.rows if r["key"] == "contact_ahead_cm")["mine"][1]
    assert scene["reach"] == f"腰から前へ{ahead:.0f}cm"
    assert abs(scene["pose"][scene["wrist"]][0]) * 100 == pytest.approx(ahead, abs=8)      # 絵は、打点にいちばん近いコマ

    _record(tmp_path)                                                   # 同じ数字でやり直しても、文章は残る
    assert report.build_reports("s01", store=store)[0]["coach"]
    _record(tmp_path, seed=3, turn_deg=60.0)
    assert report.build_reports("s01", store=store)[0]["coach"] is None
    assert "載せません" in capsys.readouterr().out


def test_the_previous_lesson_is_the_last_one_before(tmp_path):
    for seed, day in enumerate(("2026-12-01", "2026-12-08", "2026-12-15")):
        _record(tmp_path, seed, day)
    find = lambda day, **kw: (records.previous("s01", day, *WHERE, tmp_path / "store", **kw) or {}).get("date")
    assert find("2026-12-15") == "2026-12-08" and find("2026-12-01") is None
    assert find("2026-12-15", before="2026-12-01") == "2026-12-01"


def test_a_domain_without_evidence_gives_an_empty_table():
    assert domains.evidence("tennis_backhand") == ([], {})
    assert domains.evidence("tennis_forehand") == (EVIDENCE, PAPERS)


def test_ask_returns_the_text_and_who_answered():
    client = _Client("本文")
    assert L.ask("s", "p", "m", client) == ("本文", "answered-by")
    assert client.sent[0]["output_config"] == {"effort": "high"} and client.sent[0]["fallbacks"] == "default"
