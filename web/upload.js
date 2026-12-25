/**
 * 動画を入れ、本人の打球を選び、解析が終わるのを待つ画面。
 *
 *     upload.html          動画を入れるところから
 *     upload.html?id=…     入れた動画の続きから
 *
 * 仕事は pipeline/uploads.py がする。ここは、いまの様子（job）を聞いて、それに合う画面を出すだけ。
 */
import { day, esc } from "./coach.js";

const $ = (id) => document.getElementById(id), app = $("app");
const KIND = { forehand: "フォア", backhand: "バック", overhead: "サーブ" };
const STROKE = { forehand: "tennis_forehand", backhand: "tennis_backhand", overhead: "tennis_serve" };
const VIEW = { side: "横", front: "前", behind: "後ろ" };
const TYPES = /\.(mov|mp4|m4v)$/i;
const PART = { sam3d: "体の形", gvhmr: "姿勢" };             // 1本を、この順に2回復元する
const DOLLARS = (c) => (c.kind === "overhead" ? 0.09 : 0.05);  // 1本あたり（README の実測）。サーブは、構えから切り出すので長い
const ENOUGH = 5;                                           // 「変わったか」を判定するのに要る本数
const NEW = "+";                                            // 「新しい生徒」。記号には使えない字

const ic = (d) => `<svg class="ic" viewBox="0 0 24 24" aria-hidden="true">${d}</svg>`;
const ICON = {
  film: ic('<rect x="3" y="5" width="13" height="14" rx="2.5"/><path d="M16 10.5l5-3v9l-5-3z"/>'),
  check: ic('<path d="M5 12.5l4.5 4.5L19 7.5"/>'), zoom: ic('<circle cx="10.5" cy="10.5" r="6"/><path d="M15 15l5 5"/>'),
  next: ic('<path d="M9 5l7 7-7 7"/>'), back: ic('<path d="M15 5l-7 7 7 7"/>'), sheet: ic('<path d="M6 3h9l4 4v14H6zM9 12h7M9 16h7"/>'),
  stand: ic('<rect x="7" y="3" width="10" height="7" rx="1.5"/><path d="M12 10v5M12 13l-5 8M12 13l5 8"/>'),
  body: ic('<circle cx="12" cy="4.5" r="2"/><path d="M12 7v7M7 10h10M12 14l-3.5 7M12 14l3.5 7"/>'),
  lens: ic('<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="12" r="3.5"/>'),
  sound: ic('<path d="M4 9.5v5h3.5L12 19V5L7.5 9.5zM15.5 9a4 4 0 010 6M18 6.5a8 8 0 010 11"/>'),
};

let options, job = null;
let back = null;                                            // 済んだところへ戻っているとき、"form" か "choose"
let picks = new Set(), only = null, timer = 0;

const minutes = (s) => (s < 60 ? `${Math.round(s)}秒` : `${Math.floor(s / 60)}分${Math.round(s % 60) ? `${Math.round(s % 60)}秒` : ""}`);
const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const film = (path) => `uploads/${job.id}/${path}`;
const card = (c) => `<video src="${film(`clips/cards/${String(c.no).padStart(2, "0")}.mp4`)}" muted loop playsinline ${matchMedia("(prefers-reduced-motion:reduce)").matches ? "" : "autoplay"}></video>`;
const usable = () => job.strokes.filter((c) => c.clip);
const say = (text) => { $("notice").innerHTML = text ? `<div class="warn">${esc(text)}</div>` : ""; if (text) $("notice").scrollIntoView({ block: "nearest" }); };

async function api(path, how) {
  const r = await fetch(`api/${path}`, how).catch(() => { throw new Error("サーバーにつながりません。web/devserver.py が動いているか確かめてください"); });
  const res = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(res.error || `うまくいきませんでした（${r.status}）`);
  return res;
}
/** 次の段階を始める。断られたら、理由を出して今の画面に残る */
async function begin(step, asked) {
  try { job = await api(`uploads/${job.id}/${step}`, { method: "POST", body: JSON.stringify(asked) }); }
  catch (e) { return say(e.message); }
  back = null;
  render();
}

// ---- 1 動画を入れる -------------------------------------------------------------
const first = {
  html: () => `<div class="first">
    <section class="block" id="drop">${ICON.film}<h2 tabindex="-1">ここに動画を入れる</h2>
      <p class="mute">ラリーやサーブ練習の動画を、そのまま入れられます（MOV・MP4）</p>
      <button class="main" id="open">動画を選ぶ</button><input type="file" id="file" accept=".mov,.mp4,.m4v,video/mp4,video/quicktime" hidden>
      <p class="small mute">iPhone で撮った動画は、AirDrop で Mac に送ってから入れてください</p></section>
    <section class="block"><h3>うまく測れる撮り方</h3><ul class="tips">
      <li>${ICON.stand}<span><b>三脚で固定して、横から</b><span class="small mute">フォアとバックは前から、サーブは後ろからでも測れます</span></span></li>
      <li>${ICON.body}<span><b>本人を一番大きく、足まで入れる</b><span class="small mute">一番大きく写っている人を追いかけます</span></span></li>
      <li>${ICON.lens}<span><b>レンズは1倍、60fps</b><span class="small mute">0.5倍の広角だと、体の大きさを見誤ります</span></span></li>
      <li>${ICON.sound}<span><b>音を消さない</b><span class="small mute">打った瞬間を、打球の音で決めています</span></span></li></ul></section></div>`,
  ready() {
    const drop = $("drop"), file = $("file");
    $("open").onclick = () => file.click();
    file.onchange = () => file.files[0] && send(file.files[0]);
    drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
    drop.ondragleave = () => drop.classList.remove("over");
    drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); if (e.dataTransfer.files[0]) send(e.dataTransfer.files[0]); };
  },
};

function send(file) {
  if (!TYPES.test(file.name)) return say("MOV か MP4 の動画を入れてください");
  say("");
  const x = new XMLHttpRequest();
  $("drop").innerHTML = `${ICON.film}<h2>動画を読み込んでいます</h2><p class="mute">${esc(file.name)}</p><div class="bar"><i id="sent"></i></div><button class="plain" id="quit">やめる</button>`;
  $("quit").onclick = () => { x.abort(); render(); };
  x.upload.onprogress = (e) => { $("sent").style.width = `${e.loaded / e.total * 100}%`; };
  x.onload = () => {
    let res = {};
    try { res = JSON.parse(x.responseText); } catch { /* 下で、うまくいかなかったと伝える */ }
    if (x.status === 200) { job = res; history.replaceState(null, "", `?id=${job.id}`); }
    render();
    if (x.status !== 200) say(res.error || "動画を読み込めませんでした");
  };
  x.onerror = () => { render(); say("動画を送れませんでした。web/devserver.py が動いているか確かめてください"); };
  x.open("POST", "api/uploads");
  x.setRequestHeader("X-Name", encodeURIComponent(file.name));
  x.send(file);
}

// ---- 1 撮り方 -------------------------------------------------------------------
/** コートを上から見た図。カメラの場所と、写る範囲 */
function court(view) {
  const [x, y, turn] = { side: [131, 56, 180], front: [75, 15, 90], behind: [75, 97, -90] }[view];
  return `<svg viewBox="0 0 150 108" aria-hidden="true"><path d="M30 20h90v82H30z" fill="none" stroke="#4d6157" stroke-width="1.5"/><path d="M20 20h110" stroke="#93a59b" stroke-width="3"/><text x="130" y="13" text-anchor="end">ネット</text>
    <g transform="translate(${x} ${y}) rotate(${turn})"><path d="M6 0L${view === "side" ? 66 : 52} -19V19z" fill="#338ced" opacity=".28"/><rect x="-9" y="-7" width="16" height="14" rx="3" fill="#338ced"/><circle r="3.4" fill="#0e1311"/></g>
    <circle cx="75" cy="56" r="7" fill="#eef3f0"/><path d="M75 45V32m-4 4.5L75 32l4 4.5" fill="none" stroke="#eef3f0" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
}

/** 入れ忘れたときに出す文。ブラウザの言葉まかせにしない */
const ASK = { student: "だれの動画か、選んでください", fresh: "新しい生徒の記号を、半角の英数字で入れてください", date: "撮った日を、今日までの日付で入れてください" };

const form = {
  html() {
    const { info } = job, known = options.students, [past, then] = job.before[0] ?? [], today = new Date().toLocaleDateString("sv");
    // 前に記録した動画か、生徒が1人だけのときは、選んでおく。ほかは選んでもらう（別の生徒の記録に混ぜないため）
    const who = job.student ?? past ?? (known.length === 1 ? known[0].id : known.length ? null : NEW);
    const was = job.student ? job : known.find((s) => s.id === who), fresh = !!who && !known.some((s) => s.id === who);
    const chip = (name, value, text, on) => `<label class="chip"><input type="radio" name="${name}" value="${value}" ${on ? "checked" : ""} required><span>${text}</span></label>`;
    const view = (v, name, note) => `<label class="view"><input type="radio" name="view" value="${v}" ${(was?.view ?? "side") === v ? "checked" : ""} required>${court(v)}<b>${name}</b><span>${note}</span></label>`;
    const care = [info.fps < 45 && `${Math.round(info.fps)}fps の動画です。このまま使えますが、次からは60fpsで撮ると、打点の姿勢がもっと正確になります`,
      info.seconds > 600 && "長い動画です。打つところだけに切っておくと、早く済みます",
      job.before.length && `この動画の打球は、前にも記録しています（${job.before.map(([s, d]) => `${s} の ${day(d)}`).join("、")}）。同じ生徒・同じ日で続けると、今回選ぶ打球に入れ替わります`].filter(Boolean);
    return `<section class="block about"><div>
        <div class="poster"><img src="${film("poster.jpg")}" alt="入れた動画の1コマ"></div>
        <p class="facts"><span>${esc(job.name)}</span><span>${minutes(info.seconds)}</span><span>${info.width}×${info.height}</span><span>${Math.round(info.fps)}fps</span></p>
        ${info.sound ? "" : '<div class="warn">音が入っていません。打った瞬間を打球の音で決めているので、この動画は使えません。</div>'}
        ${care.map((t) => `<p class="small note">${esc(t)}</p>`).join("")}
        ${job.same ? `<p class="small">同じ動画が、前にも入っています。<a href="?id=${job.same}">前のものを開く</a></p>` : ""}
        <p><button class="plain" data-do="remove">ほかの動画にする</button></p></div>
      <form id="form" novalidate><h2 tabindex="-1">どんな動画ですか</h2>
        <fieldset><legend>だれの動画か</legend><div class="chips">${known.map((s) => chip("student", esc(s.id), esc(s.id), s.id === who)).join("")}${chip("student", NEW, "新しい生徒", fresh)}</div>
          <div class="row" id="fresh"><label>記号　<input type="text" name="fresh" value="${esc(fresh && job.student || options.next)}" pattern="[A-Za-z0-9_\\-]{1,40}" size="8" required></label><p class="small mute">本名は使わず、記号で残します。だれがどの記号かは、手元に控えておいてください。</p></div></fieldset>
        <fieldset><legend>撮った日</legend><input type="date" name="date" value="${job.date ?? then ?? info.taken ?? today}" max="${today}" required aria-label="撮った日">
          <span class="small mute">　${job.date ? "" : then ? "前に記録した日です" : info.taken ? "動画に書いてあった日です" : "動画に日付が無かったので、今日にしてあります"}</span></fieldset>
        <fieldset><legend>どこから撮ったか</legend><div class="views">${view("side", "横から", "打点が、体のどれだけ前かを測れます。サーブは、胸が見える側から")}${view("front", "前から（ネット側）", "打点が、体からどれだけ離れているかを測れます。サーブは測れません")}${view("behind", "後ろから", "フォアとバックは、膝と肩の回り方だけ。サーブは、打点も測れます")}</div></fieldset>
        <fieldset><legend>利き手</legend><div class="chips">${chip("hand", "right", "右", was?.hand !== "left")}${chip("hand", "left", "左", was?.hand === "left")}</div></fieldset>
        <details ${job.lens === 48 || job.error ? "open" : ""}><summary>細かい設定</summary><div class="chips" role="group" aria-label="レンズ">${chip("lens", 24, "1倍のレンズ", job.lens !== 48)}${chip("lens", 48, "2倍のレンズ", job.lens === 48)}</div>
          <label class="row"><input type="checkbox" name="keen" ${job.keen ? "checked" : ""}>感度を上げて探す（打球が見つからないとき。ほかの動きも混ざりやすくなります）</label></details>
        <div class="row"><button class="main" ${info.sound ? "" : "disabled"}>打球を見つける</button><span class="small mute">約${minutes(Math.round(expected() / 5) * 5)}。この段階では、動画は Mac の外に出ません。</span>${job.state === "found" ? '<button type="button" class="plain push" data-do="back">打球の一覧に戻る</button>' : ""}</div></form></section>`;
  },
  ready() {
    const f = $("form"), tidy = () => { $("fresh").hidden = f.fresh.disabled = f.student.value !== NEW; };
    let own = !!job.view;                                   // 向きを自分で選んだら、生徒を変えても動かさない
    f.onchange = (e) => {
      const s = e.target.name === "student" && options.students.find((x) => x.id === e.target.value);
      if (e.target.name === "view") own = true;
      if (s) f.hand.value = s.hand;
      if (s && !own) f.view.value = s.view;                 // その生徒の、前回の撮り方
      tidy();
    };
    f.onsubmit = (e) => {
      e.preventDefault();
      const lacks = [...f.elements].find((x) => !x.checkValidity());
      if (lacks) { lacks.focus(); return say(ASK[lacks.name]); }
      const isNew = f.student.value === NEW, student = isNew ? f.fresh.value : f.student.value;
      if (isNew && options.students.some((s) => s.id.toLowerCase() === student.toLowerCase())) {        // Mac のフォルダは、大文字と小文字を区別しない
        f.fresh.focus();
        return say(`記号 ${student} は、もう使っています。同じ生徒なら、上の一覧から選んでください。別の生徒なら、違う記号にしてください`);
      }
      begin("find", { student, date: f.date.value, view: f.view.value, hand: f.hand.value, lens: +f.lens.value, keen: f.keen.checked });
    };
    tidy();
  },
};

// ---- 2 打球を選ぶ ---------------------------------------------------------------
/** はじめに選んでおく打球。打ち方ごとに10本まで、始めから終わりまで均等に */
function firstPicks() {
  if (job.choice) return new Set(job.choice.picks);
  const out = [];
  for (const kind of [...Object.keys(KIND), null]) {
    const all = usable().filter((c) => c.kind === kind), n = Math.min(all.length, 10, options.max - out.length);
    for (let i = 0; i < n; i++) out.push(all[n > 1 ? Math.round(i * (all.length - 1) / (n - 1)) : 0].no);
  }
  return new Set(out);
}

/** 次回までのテーマの選択肢。選んだ打ち方で測れるものだけを出す。項目が同じ打ち方（フォアとバック）は、まとめる */
function themeOptions(kinds, chosen) {
  const groups = new Map();
  for (const k of kinds.length ? kinds : ["forehand"]) {
    const list = JSON.stringify(options.themes[job.view][STROKE[k]]);
    groups.set(list, [...(groups.get(list) ?? []), KIND[k]]);
  }
  return '<option value="">決めない</option>' + [...groups].map(([list, names]) => {
    const items = JSON.parse(list).map(([k, t]) => `<option value="${k}" ${k === chosen ? "selected" : ""}>${esc(t)}</option>`).join("");
    return groups.size > 1 ? `<optgroup label="${names.join("・")}">${items}</optgroup>` : items;
  }).join("");
}

const choose = {
  html() {
    picks = firstPicks(); only = null;
    const all = usable(), kinds = Object.keys(KIND).filter((k) => all.some((c) => c.kind === k));
    const lost = job.strokes.filter((c) => !all.includes(c)).map((c) => `<li><b>${clock(c.contact)}</b>${esc(c.problem)}</li>`);
    return `<section class="block"><h2 tabindex="-1">本人の打球を選ぶ</h2>
        <p class="mute">${all.length ? `${minutes(job.info.seconds)}の動画から、${all.length}本見つかりました。ほかの人の打球や、打っていない動きが混ざっていたら外してください。${kinds.includes("overhead") ? "スマッシュもサーブと数えているので、外してください。" : ""}` : "解析に使える打球がありませんでした。"}</p>
        <div class="row"><div class="seg" role="group" aria-label="打ち方で絞る" ${kinds.length > 1 ? "" : "hidden"}>${[["", `すべて ${all.length}`], ...kinds.map((k) => [k, `${KIND[k]} ${all.filter((c) => c.kind === k).length}`])].map(([k, t]) => `<button data-only="${k}" aria-pressed="${!k}">${t}</button>`).join("")}</div>
          <button class="plain" data-do="all">全部選ぶ</button><button class="plain" data-do="none">全部はずす</button>
          <span class="push small mute">生徒 ${esc(job.student)}・${day(job.date)}・${VIEW[job.view]}から・${job.hand === "left" ? "左" : "右"}利き　${job.state === "done" ? '<button class="plain small" data-do="back">結果に戻る</button>' : '<button class="plain small" data-do="form">直す</button>'}</span></div>
        <div class="grid">${all.map((c) => `<div class="stroke" data-kind="${c.kind ?? ""}"><button class="pick" data-no="${c.no}" aria-pressed="false" aria-label="${c.no}番 ${KIND[c.kind] ?? "打ち方は不明"}">${card(c)}<span class="no">${c.no}</span><span class="tick">${ICON.check}</span></button>
          <div class="cap"><span>${KIND[c.kind] ?? "打ち方は不明"}　<span class="mute">${clock(c.contact)}</span></span><button class="zoom" data-zoom="${c.no}" aria-label="${c.no}番を大きく見る">${ICON.zoom}見る</button></div></div>`).join("")}</div>
        ${lost.length ? `<details><summary>使えなかった打球 ${lost.length}本</summary><ul class="lost">${lost.join("")}</ul></details>` : ""}
        <p class="small mute" ${job.state === "done" ? "hidden" : ""}>${job.keen ? "感度を上げて探した結果です。" : '足りない打球があるときは、<button class="plain small" data-do="keen">感度を上げて探し直す</button>'}</p></section>
      <section class="block"><form id="form"><div class="sets">
        ${Object.keys(KIND).map((k) => {
          const refs = options.references.filter((r) => r.domain === STROKE[k] && r.view === job.view && r.hand === (job.hand === "left" ? "L" : "R"));
          const on = job.choice ? job.choice.references[STROKE[k]] ?? "" : refs[0]?.id;
          return refs.length ? `<fieldset data-for="${k}"><legend>${KIND[k]}のお手本</legend><div class="chips">${[...refs.map((r) => [r.id, r.label]), ["", "並べない"]].map(([id, t]) => `<label class="chip"><input type="radio" name="${STROKE[k]}" value="${esc(id)}" ${id === on ? "checked" : ""}><span>${esc(t)}</span></label>`).join("")}</div></fieldset>` : "";
        }).join("")}
        <fieldset><legend>次回までのテーマ（任意）</legend><select name="theme"></select>
          <p class="small mute">次に撮ったとき、これが変わったかどうかを一番に見ます</p></fieldset>
        ${options.ai ? `<fieldset><legend>AIレポート</legend><label class="row"><input type="checkbox" name="ai" ${job.choice && !job.choice.ai ? "" : "checked"}>直すところと練習メニューを書いてもらう</label>
          <textarea name="about" maxlength="300" placeholder="コーチから伝えておくこと（例：初級者。低い球が苦手）。名前は書かないでください" aria-label="コーチから伝えておくこと">${esc(job.choice?.about)}</textarea></fieldset>` : ""}</div></form></section>
      <div class="go"><div><b id="count"></b><div class="small" id="kinds"></div></div><div class="small" id="cost"></div>
        <button class="main push" id="build">3Dにして解析する</button></div>`;
  },
  ready() {
    this.themed = null;
    this.tidy();
    $("build").onclick = () => {
      const f = $("form"), references = {};
      for (const k of Object.values(STROKE)) if (f[k]?.value) references[k] = f[k].value;
      begin("build", { picks: [...picks], references, theme: f.theme.value, ai: !!f.ai?.checked, about: f.about?.value });
    };
  },
  /** 選んでいるものを画面に出す。動画が最初に戻らないよう、作り直さずに印だけ変える */
  tidy() {
    const n = picks.size, kind = (k) => usable().filter((c) => c.kind === k && picks.has(c.no)).length;
    const kinds = Object.keys(KIND).filter(kind), few = kinds.filter((k) => kind(k) < ENOUGH), theme = $("form").theme;
    if (String(kinds) !== this.themed) {                    // 打ち方の組が変わったときだけ。選んであるテーマは、残っていれば動かさない
      theme.innerHTML = themeOptions(kinds, this.themed === null ? job.choice?.theme : theme.value);
      this.themed = String(kinds);
    }
    for (const b of document.querySelectorAll(".pick")) b.setAttribute("aria-pressed", String(picks.has(+b.dataset.no)));
    for (const s of document.querySelectorAll(".stroke")) s.hidden = !!only && s.dataset.kind !== only;
    for (const b of document.querySelectorAll("[data-only]")) b.setAttribute("aria-pressed", String((only ?? "") === b.dataset.only));
    for (const f of document.querySelectorAll("[data-for]")) f.hidden = !kind(f.dataset.for);
    $("count").textContent = n ? `${n}本を選択中` : "打球を選んでください";
    $("kinds").textContent = n > options.max ? `一度に解析できるのは${options.max}本までです` : few.length ? `${few.map((k) => KIND[k]).join("と")}は、${ENOUGH}本以上あると、次回「変わったか」を判定できます` : "";
    const left = toMake(picks);
    $("cost").innerHTML = !n ? "" : left.length ? `約${expected(picks) / 60}分・約${left.reduce((a, c) => a + DOLLARS(c), 0).toFixed(1)}ドル<br>選んだ打球だけを、クラウド（Modal）に送ります` : "3Dは済んでいるので、すぐに終わります";
    $("build").textContent = n && !left.length ? "作り直す" : "3Dにして解析する";
    $("build").disabled = !n || n > options.max;
  },
};

function zoom(no) {
  const all = usable().filter((c) => !only || c.kind === only), i = all.findIndex((c) => c.no === no), c = all[i], box = $("player");
  const go = (k) => `<button data-zoom="${all[k]?.no ?? ""}" ${all[k] ? "" : "disabled"} aria-label="${k < i ? "前" : "次"}の打球">${k < i ? ICON.back : ICON.next}</button>`;
  box.innerHTML = `<video src="${film(`clips/${c.clip}`)}" controls autoplay loop playsinline></video>
    <div class="row">${go(i - 1)}${go(i + 1)}<span><b>${c.no}番</b>　${KIND[c.kind] ?? "打ち方は不明"}　<span class="mute">${clock(c.contact)}</span></span>
      <button class="push" data-toggle="${c.no}">${picks.has(c.no) ? "外す" : "選ぶ"}</button><button class="main" data-do="close">閉じる</button></div>`;
  if (!box.open) box.showModal();
}

// ---- 待っている間 ----------------------------------------------------------------
/** 選んだ打球のうち、まだ3Dにしていないもの */
const toMake = (list) => job.strokes.filter((c) => new Set(list).has(c.no) && !job.made.includes(c.no));
/** ふつうにかかる秒数。打球を探すのは動画の長さしだい、3Dは10本ずつ同時に進む（README の実測） */
function expected(list) {
  if (!list) return 10 + job.info.seconds * 0.4;
  const left = toMake(list);
  return !left.length ? 10 + 3 * [...list].length : left.length > 10 ? 480 : left.some((c) => c.kind === "overhead") ? 360 : 300;
}

const busy = {
  html() {
    const cards = job.running === "build" ? job.strokes.filter((c) => job.choice.picks.includes(c.no)) : [];
    const stage = (key, name, more = "") => `<li data-stage="${key}"><span class="lamp">${ICON.check}</span><div>${name}${more}</div></li>`;
    return `<section class="block"><h2 tabindex="-1">${job.running === "find" ? "打球を探しています" : "解析しています"}</h2>
      <p class="mute">${job.running === "find" ? "人の動きと、打球の音を調べています。動画は Mac の外に出ていません。" : "この画面は閉じてもかまいません。一覧の「途中の動画」から戻れます。Mac は、開いたまま置いてください。"}</p>
      <div class="bar" role="progressbar" aria-label="進み具合" aria-valuemin="0" aria-valuemax="100"><i id="done"></i></div><p class="small mute" id="time" style="margin-top:8px"></p>
      ${job.running === "find" ? "" : `<ol class="stages">
        ${stage("cloud", '<span id="cloud"></span>', `<div class="tiles">${cards.map((c) => `<div class="tile" data-tile="${c.no}">${card(c)}<div class="bar"><i></i></div><span></span></div>`).join("")}</div>`)}
        ${stage("pages", "見比べるページを作る")}${job.choice.ai ? stage("coach", "AIレポートを書いてもらう") : ""}${stage("report", "生徒に渡すレポートを作る")}</ol>`}
      <p style="margin:22px 0 0"><button id="stop">やめる</button></p></section>`;
  },
  ready() {
    $("stop").onclick = async () => {
      $("stop").disabled = true; $("stop").textContent = "止めています…";
      try { job = await api(`uploads/${job.id}/stop`, { method: "POST" }); render(); } catch (e) { say(e.message); }
    };
    this.tidy();
  },
  tidy() {
    const { stage = "cloud", parts = {} } = job.progress, spent = Math.max(0, job.now - job.since), n = Object.keys(parts).length;
    const all = expected(job.running === "build" ? job.choice.picks : null), late = spent > all * 1.1;
    const part = (no) => Object.keys(PART).filter((p) => parts[no]?.[p] === "done").length, through = n ? Object.keys(parts).reduce((a, no) => a + part(no), 0) / n / 2 : 0;
    // 3D復元は2回に分かれてまとまって終わる。間が止まって見えないよう、時間の分も足す
    const share = { wait: 0, cloud: Math.max(through * 0.85, Math.min(0.8, spent / all * 0.85)), pages: 0.88, coach: 0.93, report: 0.97 }[stage];
    const done = Math.round(100 * (job.running === "find" ? Math.min(0.95, spent / all) : share));
    $("done").style.width = `${done}%`; $("done").parentElement.setAttribute("aria-valuenow", done);
    $("time").textContent = stage === "wait" ? "ほかの動画の解析が終わるのを待っています" : `${minutes(spent)}たちました（ふつう${minutes(Math.round(all / 5) * 5)}ほど${late ? "。少し長くかかっています" : ""}）`;
    document.title = `${done}% ${job.running === "find" ? "打球を探しています" : "解析しています"}`;
    if (job.running === "find") return;
    const order = ["cloud", "pages", "coach", "report"], at = order.indexOf(stage);
    for (const li of document.querySelectorAll("[data-stage]")) { const i = order.indexOf(li.dataset.stage); li.className = i < at || (i === 0 && at > 0) ? "past" : i === at ? "now" : ""; }
    $("cloud").textContent = `選んだ打球を3Dにする　${at > 0 ? "" : `${Object.keys(parts).filter((no) => part(no) === 2).length}／${n || job.choice.picks.length}本`}`;
    for (const t of document.querySelectorAll("[data-tile]")) {
      const no = t.dataset.tile, k = at > 0 ? 2 : part(no), now = Object.entries(parts[no] ?? {}).find(([, s]) => s !== "done");
      t.classList.toggle("done", k === 2);
      t.querySelector("i").style.width = `${k * 50 + (now ? 12 : 0)}%`;
      t.querySelector("span").textContent = k === 2 ? "できました" : now?.[1] === "failed" ? "失敗" : now ? PART[now[0]] : "順番待ち";
    }
  },
};

async function poll() {
  const was = job;
  let trouble = "";
  const now = await api(`uploads/${was.id}`).catch((e) => { trouble = e.message; return was; });
  if (job !== was) return;                                  // 聞いている間に「やめる」が済んだ。この返事は古い
  job = now;
  say(trouble);
  if (now.running !== was.running || now.state !== was.state) return render();
  busy.tidy();
  timer = setTimeout(poll, 1000);
}

// ---- 3 できた -------------------------------------------------------------------
const done = {
  html() {
    const { pages, notes } = job.result, link = (href, pic, title, sub) => `<li><a href="${esc(href)}">${pic}<span><b>${esc(title)}</b><span class="small mute">${esc(sub)}</span></span><span class="arrow">${ICON.next}</span></a></li>`;
    return `<section class="block"><h2 tabindex="-1">できました</h2><p class="mute">生徒 ${esc(job.student)}・${day(job.date)}</p>
        ${notes.length ? `<div class="warn">${notes.map(esc).join("<br>")}</div>` : ""}
        <ul class="made">${pages.map((p) => link(`compare.html?set=${p.name}`, `<img src="data/compare/${esc(p.name)}/mine_1.jpg" alt="">`, `${p.title}　${p.count}本を${p.ref || p.count > 1 ? "見比べる" : "見る"}`, p.ref ? `${p.ref}${p.count > 1 ? "や、本人のほかの打球" : ""}と並べられます` : p.count > 1 ? "本人の打球どうしを並べられます" : "映像と3Dを、いっしょに動かして見られます")).join("")}
          ${link(`report.html?student=${job.student}`, `<span class="sheet">${ICON.sheet}</span>`, "生徒に渡すレポート", "いちばん新しい日の数字と、前回との比較。印刷できます")}</ul>
        ${options.ai ? "" : '<p class="small mute" style="margin-top:14px">直すところと練習メニュー（AIレポート）は、まだ付いていません。付けるには、はじめに1回だけ準備が要ります。手順は README の「レッスンで使う」にあります。</p>'}</section>
      <section class="block row"><button data-do="choose">打球を選び直す</button><a class="button" href="upload.html">別の動画を解析する</a><button class="plain push" data-do="remove">この動画と記録を消す</button></section>`;
  },
};

function sure() {
  const box = $("sure"), made = job.state === "done";
  box.innerHTML = `<h3>${made ? "この動画と記録を消しますか" : "この動画をやめますか"}</h3>
    <p class="small">${made ? `ここで解析した打球を、${esc(job.student)} の ${day(job.date)} の記録から外し、3Dのデータも消します。ほかの動画から記録した打球は残ります。元に戻せません。` : "ここに入れた写しを消します。"}元の動画は、そのまま残ります。</p>
    <div class="row"><button class="main push" data-do="really">${made ? "消す" : "やめる"}</button><button data-do="close" autofocus>戻る</button></div>`;      // Enter だけで消えないように、「戻る」を選んでおく
  box.showModal();
}

// ---- 画面を出す ------------------------------------------------------------------
function render() {
  clearTimeout(timer);
  const [at, screen] = !job ? [1, first] : job.running ? [job.running === "find" ? 2 : 3, busy] : back === "form" || (!back && job.state === "ready") ? [1, form] : back === "choose" || job.state === "found" ? [2, choose] : [4, done];
  $("steps").innerHTML = ["動画", "打球を選ぶ", "解析"].map((t, i) => `<li class="${i + 1 < at ? "past" : ""}" ${i + 1 === at ? 'aria-current="step"' : ""}><i>${i + 1 < at ? "✓" : i + 1}</i>${t}</li>`).join("");
  document.title = at === 4 ? "できました" : "動画を解析する";
  say(job && !job.running ? job.error : "");
  app.innerHTML = screen.html();
  screen.ready?.();
  if (job) app.querySelector("h2")?.focus({ preventScroll: true });
  scrollTo(0, 0);
  if (job?.running) timer = setTimeout(poll, 1000);
}

document.addEventListener("click", async (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  const { no, zoom: big, toggle, only: kind, do: what } = b.dataset, flip = (n) => { if (!picks.delete(n)) picks.add(n); choose.tidy(); };
  if (no) flip(+no);
  if (big) zoom(+big);
  if (toggle) { flip(+toggle); b.textContent = picks.has(+toggle) ? "外す" : "選ぶ"; }
  if (kind !== undefined) { only = kind || null; choose.tidy(); }
  if (what === "all" || what === "none") { for (const c of usable()) if (!only || c.kind === only) picks[what === "all" ? "add" : "delete"](c.no); choose.tidy(); }
  if (["form", "choose", "back"].includes(what)) { back = what === "back" ? null : what; render(); }
  if (what === "keen") begin("find", { ...job, keen: true });
  if (what === "remove") sure();
  if (what === "close") b.closest("dialog").close();
  if (what === "really") {
    b.disabled = true; b.textContent = "消しています…";
    try { await api(`uploads/${job.id}`, { method: "DELETE" }); location.href = "upload.html"; } catch (err) { $("sure").close(); say(err.message); }
  }
});
$("player").addEventListener("close", () => { $("player").innerHTML = ""; });          // 音を止める
document.addEventListener("dragover", (e) => e.preventDefault());                        // 枠の外に落としても、動画が画面いっぱいに開かないように
document.addEventListener("drop", (e) => e.preventDefault());

try {
  const id = new URLSearchParams(location.search).get("id");
  options = await api("options");
  if (id) job = await api(`uploads/${encodeURIComponent(id)}`).catch((e) => { history.replaceState(null, "", "upload.html"); throw e; });
  render();
} catch (e) {
  if (options) render(); else app.innerHTML = "";
  say(e.message);
}
