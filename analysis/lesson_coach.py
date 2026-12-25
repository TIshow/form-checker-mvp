"""レッスン1回ぶんの数字から、生徒に渡す文章（AIレポート）を生成AIに書かせる。

良いところ・いちばん直したいところ・練習メニュー・次に撮るときを、専門用語を知らない生徒に読める言葉で出す。

## 生成AIに任せないこと

測るのは `domains/`、前回と比べるのは `progress.py`。生成AIは、数字を言葉にして、練習を選ぶだけ。
書いてきた文章は、載せる前に `problems()` が機械的に確かめる:

- 文中の数字が、渡した材料にあるか（自分で計算した数字や、覚えている「基準値」を混ぜない）
- 裏づけに挙げた研究が、根拠表で tier A / B かつ本文確認のものか
- 指している番号（何本目、何球目）と場面が、実際にあるか

助言が正しいかどうかまでは確かめられない。だから画面に「最後はコーチが確かめてください」と出す。

## 生成AIに渡すもの

数字と根拠表だけ。映像・生徒の名前や記号・日付は渡さない。
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date

import domains
from analysis.progress import CHANGED, NO_DATA, TOO_FEW, WITHIN
from domains.base import TIER_A, TIER_B, short

MODEL = "claude-opus-5-6"
#: 考える量も含めた上限。少ないと、考えている途中で切れて答えが返らない
MAX_TOKENS = 16000
NONE = "none"

SYSTEM = """あなたは、スポーツのコーチの助手です。レッスンで撮った動作（打球や投球など）の数字を読み、コーチが生徒に渡す文章を日本語で書きます。
読むのは、専門用語を知らない生徒と、そのコーチです。コーチは、生徒に渡す前に必ず読んで確かめます。

使ってよい材料は、このあとに渡すものだけです。
- 数字は、表にあるものをそのまま使います。自分で計算した数字、覚えている基準値、根拠表に無い文献は書きません。
- 「測っていないもの」については、推測で書きません。
- 研究の裏づけに挙げられるのは、根拠表の tier が A か B の項目だけです。無ければ evidence を "none" にします。
  広く言われていることでも、裏づけが無いものを、確かめられたことのように書きません。
- 根拠表の「注意」を守ります。良し悪しが決まっていない数字を、欠点と呼びません。
- 前回からの変化は、書いてある判定のとおりに書きます。「ばらつきの範囲内」を、変わったと書きません。
- お手本との違いは、間違いではありません。お手本の数字を、生徒の目標にしません。

書き方
- いちばん直したいところは1つに絞ります。生徒が一度に意識できるのは1つだからです。
- 練習は、その1つに直接効くものから順に並べます。道具と場所、手順、回数、できた目安まで、そのまま始められる具体さで書きます。
- 短い文で、ですます調で書きます。「腰」「手首」のように体の場所で言い、指標の名前だけで済ませません。
- どれのことかを、表の見出しのとおりに「5本目」「3球目」のように書き、see に、それを目で確かめられる番号と場面を入れます。
"""

#: 答えの各欄に何を書くか。そのまま JSON Schema の説明になる
WHAT = {
    "summary": "今日のまとめ。2〜3文。良いところを先に、次に直したいところを書く",
    "main": "いちばん直したいところ。1つだけ",
    "main.text": "何本目（何球目）で、何が起きているか。数字を入れる",
    "main.why": "なぜ、そこから直すのか",
    "strengths": "良いところ。2〜3個。続けてほしいこととして書く",
    "practice": "練習メニュー。2〜3個。いちばん直したいところに効く順",
    "practice.aim": "何のための練習か。1〜2文",
    "practice.steps": "手順。3〜4個",
    "practice.amount": "回数",
    "practice.check": "生徒かコーチがその場で見て分かる、できた目安",
    "next": "次に撮るとき。何本（何球）、どう撮り、どの数字がどうなれば良くなったと言えるか",
    "compared": "お手本と並べて見て分かること。似ているところも、違うところも書く。2〜4個。参考であって、直すべき点とは書かない",
}


@dataclass(frozen=True)
class Material:
    """生成AIに渡す材料。"""
    session: dict                       # lessons/<生徒>/<日付>/<打ち方>-<向き>/session.json
    rows: list[dict]                    # progress.table()。お手本があれば、各行に ref
    evidence: list[dict]
    papers: dict = field(default_factory=dict)
    ref_label: str | None = None        # お手本の名前
    ref_turned: bool = False            # お手本が、反対側から撮った映像か
    change: dict | None = None          # 前回があるときの progress.compare()
    about: str = ""                     # コーチが書き添えたこと（例: 初級者。低い球が苦手）

    @property
    def domain(self):
        return domains.get(self.session["domain"])

    @property
    def n(self) -> int:
        return len(self.session["swings"])

    @property
    def proven(self) -> list[str]:
        """裏づけとして挙げてよい研究。"""
        return [e["id"] for e in self.evidence if e["tier"] in (TIER_A, TIER_B) and e["verified"] != "未確認"]


def _table(m: Material) -> list[str]:
    # 1回だけなら、平均と幅は出さない。「幅が 0 なので安定している」と読み違えるため
    spread = ["平均", "最小〜最大", "最大−最小"] if m.n > 1 else []
    head = ["指標", *(f"{i}{m.domain.unit}目" for i in range(1, m.n + 1)), *spread] + ([m.ref_label] if m.ref_label else [])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in m.rows:
        show = lambda v: "測れない" if v is None else f"{v:.{r['digits']}f}"
        seen = [v for v in r["mine"] if v is not None]
        # 幅は、表に出ている数字どうしの引き算と合わせる。読む人が確かめられる
        lo, hi = (float(show(f(seen))) for f in (min, max))
        cells = [f"{r['label']}（{r['key']}、{r['unit']}。{r['note']}）", *map(show, r["mine"]),
                 *([show(sum(seen) / len(seen)), f"{show(lo)}〜{show(hi)}", show(hi - lo)] if spread else [])]
        lines.append("| " + " | ".join(cells + ([show(r.get("ref"))] if m.ref_label else [])) + " |")
    return lines


def _change(m: Material) -> list[str]:
    c = m.change
    if not c:
        return ["前回の記録は無い。今回が最初。"]
    if not c["comparable"]:
        return ["前回とは比べられない: " + "、".join(c["reasons"])]
    words = {WITHIN: "普段のばらつきの範囲内", TOO_FEW: "数が足りず、判定できない", NO_DATA: "測れなかったものが多く、比べられない"}
    out = []
    for r in c["rows"]:
        if r["before_mean"] is None or r["after_mean"] is None:
            continue
        moved = "ばらつきを超えて" + ("増えた" if r["diff"] > 0 else "減った")
        out.append(f"- {'【前回決めたテーマ】' if r['focus'] else ''}{r['label']}: 平均 {r['before_mean']:.{r['digits']}f} → "
                   f"{r['after_mean']:.{r['digits']}f} {r['unit']}。{moved if r['verdict'] == CHANGED else words[r['verdict']]}")
    return out


def _evidence(evidence: list[dict]) -> list[str]:
    out = []
    for e in evidence:
        out.append(
            f"- id={e['id']} tier={e['tier']} verified={e['verified']}\n"
            f"  主張: {e['claim']}\n"
            f"  関係する指標: {', '.join(e['metrics']) or '（直接の指標なし）'}\n"
            f"  出典: {e['source']}" + (f"（{e['location']}）" if e.get("location") else "") +
            (f"\n  注意: {e['note']}" if e.get("note") else ""))
    return out


def prompt(m: Material) -> str:
    s, d = m.session, m.domain
    phases = "、".join(f"{k}={d.phase_labels[k]}" for k in d.report_phases)
    hand = {"R": "右", "L": "左"}.get(s["swings"][0]["metrics"].get(d.side_key))
    parts = [
        (d.one, [f"{short(d.label)}、{m.n}{d.unit}。{short(d.views[s['view']])}から撮影{f'。{d.side_label}は{hand}' if hand else ''}",
                 *([f"コーチから: {m.about}"] if m.about else [])]),
        (f"1{d.unit}ずつの数字", _table(m)),
        ("前回からの変化", _change(m)),
        ("根拠表", _evidence(m.evidence) or ["まだ無い。evidence はすべて none にする"]),
        ("測り方の限界", [
            f"- スマホ1台の動画から、3Dの姿勢を推定した値（{s['method']}、{s['fps']}fps）。撮った向きに横へ動くものは確かで、奥行きは弱い",
            "- 体の大きさも推定で、実際の身長にかかわらず 1.7m 前後になる。高さや距離の違いに、身長の違いは入っていない",
            f"- 測っていないもの: {d.not_measured}",
            *([f"- {m.ref_label} は1{d.unit}だけの値。その選手の平均でも、正解でもない。時間と速さは比べていない"] if m.ref_label else []),
            *([f"- {m.ref_label} は反対側から撮った映像なので、数字にその分のずれが混ざる。小さな違いは書かない"] if m.ref_turned else [])]),
        ("see に使える場面", [phases]),
    ]
    return "\n\n".join(f"## {title}\n" + "\n".join(lines) for title, lines in parts)


def schema(m: Material) -> dict:
    """答えの形。根拠の id・番号（何本目、何球目）・場面は、あるものしか選べない。"""
    def obj(name: str = "", **fields) -> dict:
        return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False,
                **({"description": WHAT[name]} if name in WHAT else {})}

    def text(name: str = "") -> dict:
        return {"type": "string", **({"description": WHAT[name]} if name in WHAT else {})}

    def many(item: dict, name: str = "") -> dict:
        return {"type": "array", "items": item, **({"description": WHAT[name]} if name in WHAT else {})}

    evidence = {"type": "string", "enum": [*m.proven, NONE]}
    see = many(obj(stroke={"type": "integer", "enum": list(range(1, m.n + 1))},
                   phase={"type": "string", "enum": list(m.domain.report_phases)}))
    point = lambda: obj(title=text(), text=text(), evidence=evidence, see=see)
    return obj(
        summary=text("summary"),
        main=obj("main", title=text(), text=text("main.text"), why=text("main.why"), evidence=evidence, see=see),
        strengths=many(point(), "strengths"),
        practice=many(obj(title=text(), aim=text("practice.aim"), steps=many(text(), "practice.steps"),
                          amount=text("practice.amount"), check=text("practice.check"), evidence=evidence), "practice"),
        next=text("next"),
        **({"compared": many(point(), "compared")} if m.ref_label else {}))


NUMBER = re.compile(r"\d+(?:\.\d+)?")
#: 長さと角度。「10球」「3m先」のような、練習の決めごとの数字は数えない
MEASURED = re.compile(r"(\d+(?:\.\d+)?)(?:\s*(?:cm)?\s*[〜~]\s*(\d+(?:\.\d+)?))?\s*(?:cm|°|度)")


def _shape(value, want: dict, at: str = "") -> list[str]:
    """答えが schema の形をしているか。API は形を守って返すが、手で用意した答えはそうとは限らない。"""
    kind = {"object": dict, "array": list, "string": str, "integer": int}[want["type"]]
    if not isinstance(value, kind):
        return [f"{at or '答え'} の型が違います"]
    if "enum" in want and value not in want["enum"]:
        return [f"{at}: {value!r} は選べません"]
    if kind is dict:
        fields = want["properties"]
        odd = [f"{at}.{k} がありません" for k in fields if k not in value] + [f"{at}.{k} は余分です" for k in value if k not in fields]
        return odd or [p for k, w in fields.items() for p in _shape(value[k], w, f"{at}.{k}".lstrip("."))]
    if kind is list:
        return [f"{at} が空です"] * (not value and not at.endswith("see")) + \
               [p for i, v in enumerate(value, 1) for p in _shape(v, want["items"], f"{at}[{i}]")]
    return [] if kind is int or value.strip() else [f"{at} が空です"]


def problems(m: Material, answer: dict) -> list[str]:
    """載せてはいけない理由。空なら載せてよい。"""
    bad = _shape(answer, schema(m))
    if bad:
        return bad
    plain = lambda s: unicodedata.normalize("NFKC", s)
    known = {float(x) for x in NUMBER.findall(plain(prompt(m)))} | set(range(m.n + 1))
    points = [answer["main"], *answer["strengths"], *answer.get("compared", [])]
    says = [answer["summary"], *(p[k] for p in points for k in ("title", "text", "why") if k in p), *(p["aim"] for p in answer["practice"])]
    goals = [answer["next"], *(p["check"] for p in answer["practice"])]
    for texts, found in ((says, lambda s: NUMBER.findall(s)), (goals, lambda s: [x for pair in MEASURED.findall(s) for x in pair if x])):
        for t in texts:
            new = [x for x in found(plain(t)) if float(x) not in known]
            if new:
                bad.append(f"材料に無い数字 {'、'.join(new)}: 「{t}」")
    return bad


def stamp(rows: list[dict], who: str) -> str:
    """数字の指紋。記録をやり直して数字が変わったとき、前の文章を載せないための目印。who は "mine" か "ref"。"""
    values = [[r["key"], [None if v is None else round(v, r["digits"])
                          for v in (r[who] if isinstance(r.get(who), list) else [r.get(who)])]] for r in rows]
    return hashlib.sha1(json.dumps(values).encode()).hexdigest()[:12]


def fits(report: dict, rows: list[dict]) -> bool:
    """この文章が、いまの数字を見て書かれたものか。文章か表のどちらかにお手本が無ければ、生徒の数字だけを見る。"""
    who = [w for w in report["numbers"] if w == "mine" or any(w in r for r in rows)]
    return all(report["numbers"][w] == stamp(rows, w) for w in who)


def without_reference(report: dict) -> dict:
    """お手本と並べた話を外す。"""
    return {k: v for k, v in report.items() if k not in ("compared", "reference")}


def finish(m: Material, answer: dict, by: str, via: str) -> dict:
    """画面に出す形にする。出典と、いつ何が書いたかを足す。確かめに通らなければ ValueError。"""
    bad = problems(m, answer)
    if bad:
        raise ValueError("このままでは載せられません:\n" + "\n".join(f"- {b}" for b in bad))
    used = {p["evidence"] for p in [answer["main"], *answer["strengths"], *answer["practice"], *answer.get("compared", [])]}
    sources = []
    for e in m.evidence:
        if e["id"] in used:
            name, url = m.papers[re.match(r"\[(\w+)\]", e["source"])[1]]
            sources.append({"id": e["id"], "claim": e["claim"], "short": name, "url": url})
    return {**answer, "sources": sources, "reference": m.ref_label, "generated_at": date.today().isoformat(),
            "generated_by": by, "via": via,
            "numbers": {"mine": stamp(m.rows, "mine"), **({"ref": stamp(m.rows, "ref")} if m.ref_label else {})}}


def ask(system: str, prompt: str, model: str, client=None, schema: dict | None = None) -> tuple[str, str]:
    """生成AIに1回聞いて、(本文, 答えたモデル) を返す。schema を渡すと、その形の JSON だけが返る。

    安全装置が誤って断ったときは、同じ呼び出しの中で別のモデルが引き継ぐ（fallbacks）。だから、頼んだモデルと
    答えたモデルが違うことがある。client は `anthropic.Anthropic()` 互換で、テストでは偽物を渡す。
    """
    if client is None:
        import anthropic  # 任意依存。pyproject の [coach]
        client = anthropic.Anthropic()
    output = {"effort": "high", **({"format": {"type": "json_schema", "schema": schema}} if schema else {})}
    msg = client.beta.messages.create(model=model, max_tokens=MAX_TOKENS, system=system, output_config=output,
                                      messages=[{"role": "user", "content": prompt}],
                                      betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    if msg.stop_reason != "end_turn":
        raise ValueError(f"生成AIの答えが最後まで返りませんでした（{msg.stop_reason}）。もう一度実行してください")
    return next(b.text for b in reversed(msg.content) if b.type == "text"), msg.model


def run(m: Material, client=None, model: str = MODEL) -> dict:
    """生成AIに書かせる。確かめに通らなければ、理由を添えて1回だけ書き直させる。"""
    first = prompt(m)
    text, by = ask(SYSTEM, first, model, client, schema(m))
    bad = problems(m, json.loads(text))
    if bad:
        again = "\n".join([first, "", "## 前に書いた答えの直すところ", *(f"- {b}" for b in bad)])
        text, by = ask(SYSTEM, again, model, client, schema(m))
    return finish(m, json.loads(text), by, "api")
