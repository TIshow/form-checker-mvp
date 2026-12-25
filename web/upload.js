/**
 * 動画を入れ、本人の打球（投球）を選び、解析が終わるのを待つ画面。
 *
 *     upload.html          動画を入れるところから
 *     upload.html?id=…     入れた動画の続きから
 *
 * 仕事は pipeline/uploads.py がする。ここは、いまの様子（job）を聞いて、それに合う画面を出すだけ。
 * スポーツの名前・数え方・種類は api/options（domains/sports.py の表）から来る。撮り方の説明と図だけは、下の GUIDE に書く。
 */
import { day, esc } from "./coach.js";

const $ = (id) => document.getElementById(id), app = $("app");
const VIEW = { side: "横", front: "前", behind: "後ろ" };
const TYPES = /\.(mov|mp4|m4v)$/i;
const PART = { sam3d: "体の形", gvhmr: "姿勢" };             // 1本を、この順に2回復元する
const DOLLARS = 0.00045;                                    // 1コマあたり（README の実測）
const TELE = "";                                            // 「望遠・分からない」。レンズを決めずに復元する
const ENOUGH = 5;                                           // 「変わったか」を判定するのに要る数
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

const LINE = 'fill="none" stroke="#4d6157" stroke-width="1.5"', AHEAD = 'stroke="#93a59b" stroke-width="3"';
/** 撮り方の説明。views は向きごとに [名前, 測れるもの]。field は、相手（ネット、捕手）が上になる、上から見た図。side は、横のカメラを胸が見える側に置く図にする */
const GUIDE = {
  tennis: {
    films: "ラリーやサーブ練習の動画", hand: "利き手", moment: "打点", about: "初級者。低い球が苦手",
    tips: [["stand", "三脚で水平に固定して、横から", "傾くと、そのぶん体の傾きがずれます。フォアとバックは前から、サーブは後ろからでも測れます"], ["body", "本人を一番大きく、足まで入れる", "一番大きく写っている人を追いかけます"],
      ["lens", "レンズは1倍、60fps", "0.5倍の広角だと、体の大きさを見誤ります"], ["sound", "音を消さない", "打った瞬間を、打球の音で決めています"]],
    views: () => ({ side: ["横から", "打点が、体のどれだけ前かを測れます。サーブは、胸が見える側から"], front: ["前から（ネット側）", "打点が、体からどれだけ離れているかを測れます。サーブは測れません"],
      behind: ["後ろから", "フォアとバックは、膝と肩の回り方だけ。サーブは、打点も測れます"] }),
    field: `<path d="M30 20h90v82H30z" ${LINE}/><path d="M20 20h110" ${AHEAD}/><text x="130" y="13" text-anchor="end">ネット</text>`,
  },
  pitching: {
    films: "ピッチング練習の動画", hand: "投げる手", moment: "リリース", about: "高校生。制球が課題",
    tips: [["stand", "三脚で水平に固定して、横から", "傾くと、そのぶん体の傾きがずれます。胸が見える側から撮ります。右投げなら三塁側、左投げなら一塁側です"], ["body", "投げる人を一番大きく、足まで入れる", "踏み出した前足が着くところまで、枠に入れてください"],
      ["lens", "レンズは1倍、60fps", "0.5倍の広角だと、体の大きさを見誤ります。遠くからの望遠も使えます"], ["film", "続けて撮ったままでよい", "1球ずつ、自動で切り出します。5球以上あると、次に撮ったときと比べられます"]],
    views: (left) => ({ side: ["横から", `胸が見える側（${left ? "左投げなら一塁側" : "右投げなら三塁側"}）から。歩幅、体の傾き、肘の高さを測れます`],
      front: ["前から（捕手側）", "足上げ、前の膝、体の横の傾きだけ。まだ実際の動画では確かめていません"], behind: ["後ろから（二塁側）", "足上げ、前の膝、体の横の傾きだけ。まだ実際の動画では確かめていません"] }),
    field: `<circle cx="75" cy="60" r="27" ${LINE}/><path d="M69 48h12" ${AHEAD}/><path d="M70 14h10v5l-5 5-5-5z" fill="#93a59b"/><text x="86" y="22">捕手</text>`,
  },
};

let options, job = null;
let sport = null;                                           // 動画を入れる前に選んだスポーツ
let back = null;                                            // 済んだところへ戻っているとき、"form" か "choose"
let picks = new Set(), only = null, timer = 0;

const minutes = (s) => (s < 60 ? `${Math.round(s)}秒` : `${Math.floor(s / 60)}分${Math.round(s % 60) ? `${Math.round(s % 60)}秒` : ""}`);
const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
/** 作り直すと、同じ名前のまま中身が変わる。ブラウザは同じ名前の動画をしばらく読み直さないので、名前の後ろに時刻を付ける */
const fresh = (path) => `${path}?v=${job.since}`;
const film = (path) => fresh(`uploads/${job.id}/${path}`);
const card = (c) => `<video src="${film(`clips/cards/${String(c.no).padStart(2, "0")}.mp4`)}" muted loop playsinline ${matchMedia("(prefers-reduced-motion:reduce)").matches ? "" : "autoplay"}></video>`;
const usable = () => job.strokes.filter((c) => c.clip);
/** いまの動画のスポーツ。{ label, one: "打球", unit: "本", sound, kinds: { forehand: { label, domain, seconds }, … } } */
const game = () => options.sports[job.sport];
const nameOf = (c) => game().kinds[c.kind]?.label ?? "種類は不明";
/** 選んでいなければ、いちばん新しい記録と同じスポーツ */
const usual = () => sport ?? options.students[0]?.sport ?? Object.keys(options.sports)[0];
const sports = (on) => `<div class="chips" role="group" aria-label="スポーツ">${Object.entries(options.sports).map(([k, s]) => `<label class="chip"><input type="radio" name="sport" value="${k}" ${k === on ? "checked" : ""} required><span>${esc(s.label)}</span></label>`).join("")}</div>`;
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
  html: () => `<div class="sport">${sports(usual())}</div><div class="first">
    <section class="block" id="drop">${ICON.film}<h2 tabindex="-1">ここに動画を入れる</h2>
      <p class="mute">${GUIDE[usual()].films}を、そのまま入れられます（MOV・MP4）</p>
      <button class="main" id="open">動画を選ぶ</button><input type="file" id="file" accept=".mov,.mp4,.m4v,video/mp4,video/quicktime" hidden>
      <p class="small mute">iPhone で撮った動画は、AirDrop で Mac に送ってから入れてください</p></section>
    <section class="block"><h3>うまく測れる撮り方</h3><ul class="tips">${GUIDE[usual()].tips.map(([icon, what, why]) => `<li>${ICON[icon]}<span><b>${what}</b><span class="small mute">${why}</span></span></li>`).join("")}</ul></section></div>`,
  ready() {
    const drop = $("drop"), file = $("file");
    for (const b of document.getElementsByName("sport")) b.onchange = () => { sport = b.value; render(); document.querySelector("[name=sport]:checked").focus(); };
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
  for (const b of document.getElementsByName("sport")) b.disabled = true;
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
/** 上から見た図。カメラの場所と、写る範囲。横のカメラは、胸が見える側（右利きなら右）に描く */
function court(view, field, left) {
  const [x, y, turn] = { side: left ? [19, 56, 0] : [131, 56, 180], front: [75, 15, 90], behind: [75, 97, -90] }[view];
  return `<svg viewBox="0 0 150 108" aria-hidden="true">${field}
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
    const was = job.student ? job : known.find((s) => s.id === who), fresh = !!who && !known.some((s) => s.id === who), play = job.sport ?? sport ?? was?.sport ?? usual();
    const lens = job.lens === undefined ? 24 : job.lens ?? TELE;
    const chip = (name, value, text, on) => `<label class="chip"><input type="radio" name="${name}" value="${value}" ${on ? "checked" : ""} required><span>${text}</span></label>`;
    const view = (v) => `<label class="view"><input type="radio" name="view" value="${v}" ${(was?.view ?? "side") === v ? "checked" : ""} required><span class="field" data-field="${v}"></span></label>`;
    const care = [info.seconds > 600 && "長い動画です。見たいところだけに切っておくと、早く済みます",
      job.before.length && `この動画は、前にも記録しています（${job.before.map(([s, d]) => `${s} の ${day(d)}`).join("、")}）。同じ生徒・同じ日で続けると、今回選ぶものに入れ替わります`].filter(Boolean);
    return `<section class="block about"><div>
        <div class="poster"><img src="${film("poster.jpg")}" alt="入れた動画の1コマ"></div>
        <p class="facts"><span>${esc(job.name)}</span><span>${minutes(info.seconds)}</span><span>${info.width}×${info.height}</span><span>${Math.round(info.fps)}fps</span></p>
        <div class="warn" id="silent">音が入っていません。打った瞬間を打球の音で決めているので、この動画は使えません。</div>
        <p class="small note" id="coarse"></p>${care.map((t) => `<p class="small note">${esc(t)}</p>`).join("")}
        ${job.same ? `<p class="small">同じ動画が、前にも入っています。<a href="?id=${job.same}">前のものを開く</a></p>` : ""}
        <p><button class="plain" data-do="remove">ほかの動画にする</button></p></div>
      <form id="form" novalidate><h2 tabindex="-1">どんな動画ですか</h2>
        <fieldset><legend>スポーツ</legend>${sports(play)}</fieldset>
        <fieldset><legend>だれの動画か</legend><div class="chips">${known.map((s) => chip("student", esc(s.id), esc(s.id), s.id === who)).join("")}${chip("student", NEW, "新しい生徒", fresh)}</div>
          <div class="row" id="fresh"><label>記号　<input type="text" name="fresh" value="${esc(fresh && job.student || options.next)}" pattern="[A-Za-z0-9_\\-]{1,40}" size="8" required></label><p class="small mute">本名は使わず、記号で残します。だれがどの記号かは、手元に控えておいてください。</p></div></fieldset>
        <fieldset><legend>撮った日</legend><input type="date" name="date" value="${job.date ?? then ?? info.taken ?? today}" max="${today}" required aria-label="撮った日">
          <span class="small mute">　${job.date ? "" : then ? "前に記録した日です" : info.taken ? "動画に書いてあった日です" : "動画に日付が無かったので、今日にしてあります"}</span></fieldset>
        <fieldset><legend>どこから撮ったか</legend><div class="views">${Object.keys(VIEW).map(view).join("")}</div></fieldset>
        <fieldset><legend id="hand"></legend><div class="chips">${chip("hand", "right", "右", was?.hand !== "left")}${chip("hand", "left", "左", was?.hand === "left")}</div></fieldset>
        <details ${lens !== 24 || job.error ? "open" : ""}><summary>細かい設定</summary><div class="chips" role="group" aria-label="レンズ">${chip("lens", 24, "1倍のレンズ", lens === 24)}${chip("lens", 48, "2倍のレンズ", lens === 48)}${chip("lens", TELE, "望遠・分からない", lens === TELE)}</div>
          <label class="row"><input type="checkbox" name="keen" ${job.keen ? "checked" : ""}>感度を上げて探す（見つからないとき。ほかの動きも混ざりやすくなります）</label></details>
        <div class="row"><button class="main" id="go"></button><span class="small mute">約${minutes(Math.round(expected() / 5) * 5)}。この段階では、動画は Mac の外に出ません。</span>${job.state === "found" ? `<button type="button" class="plain push" data-do="back">${game().one}の一覧に戻る</button>` : ""}</div></form></section>`;
  },
  ready() {
    const { info } = job, f = $("form");
    const tidy = () => {
      const s = options.sports[f.sport.value], guide = GUIDE[f.sport.value], left = f.hand.value === "left", views = guide.views(left);
      $("fresh").hidden = f.fresh.disabled = f.student.value !== NEW;
      for (const el of document.querySelectorAll("[data-field]")) { const [name, note] = views[el.dataset.field]; el.innerHTML = `${court(el.dataset.field, guide.field, left)}<b>${name}</b><span>${note}</span>`; }
      $("hand").textContent = guide.hand;
      $("silent").hidden = info.sound || !s.sound; $("go").disabled = !info.sound && s.sound;
      $("coarse").hidden = info.fps >= 45; $("coarse").textContent = `${Math.round(info.fps)}fps の動画です。このまま使えますが、次からは60fpsで撮ると、${guide.moment}の姿勢がもっと正確になります`;
      $("go").textContent = `${s.one}を見つける`;
    };
    const own = new Set([job.view && "view", (job.sport || sport) && "sport"]);          // 自分で選んだものは、生徒を変えても動かさない
    f.onchange = (e) => {
      const s = e.target.name === "student" && options.students.find((x) => x.id === e.target.value);
      own.add(e.target.name);
      if (s) for (const k of ["hand", "view", "sport"]) if (k === "hand" || !own.has(k)) f[k].value = s[k];         // その生徒の、前回の撮り方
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
      begin("find", { student, date: f.date.value, sport: f.sport.value, view: f.view.value, hand: f.hand.value, lens: f.lens.value === TELE ? null : +f.lens.value, keen: f.keen.checked });
    };
    tidy();
  },
};

// ---- 2 使うものを選ぶ -----------------------------------------------------------
/** はじめに選んでおくもの。種類ごとに10本まで、始めから終わりまで均等に */
function firstPicks() {
  if (job.choice) return new Set(job.choice.picks);
  const out = [];
  for (const kind of [...Object.keys(game().kinds), null]) {
    const all = usable().filter((c) => c.kind === kind), n = Math.min(all.length, 10, options.max - out.length);
    for (let i = 0; i < n; i++) out.push(all[n > 1 ? Math.round(i * (all.length - 1) / (n - 1)) : 0].no);
  }
  return new Set(out);
}

/** 次回までのテーマの選択肢。選んだ種類で測れるものだけを出す。項目が同じ種類（フォアとバック）は、まとめる */
function themeOptions(kinds, chosen) {
  const groups = new Map(), about = game().kinds;
  for (const k of kinds.length ? kinds : Object.keys(about).slice(0, 1)) {
    const list = JSON.stringify(options.themes[job.view][about[k].domain]);
    groups.set(list, [...(groups.get(list) ?? []), about[k].label]);
  }
  return '<option value="">決めない</option>' + [...groups].map(([list, names]) => {
    const items = JSON.parse(list).map(([k, t]) => `<option value="${k}" ${k === chosen ? "selected" : ""}>${esc(t)}</option>`).join("");
    return groups.size > 1 ? `<optgroup label="${names.join("・")}">${items}</optgroup>` : items;
  }).join("");
}

const choose = {
  html() {
    picks = firstPicks(); only = null;
    const { one, unit, kinds: about } = game(), all = usable(), kinds = Object.keys(about).filter((k) => all.some((c) => c.kind === k));
    const lost = job.strokes.filter((c) => !all.includes(c)).map((c) => `<li><b>${clock(c.at)}</b>${esc(c.problem)}</li>`);
    return `<section class="block"><h2 tabindex="-1">本人の${one}を選ぶ</h2>
        <p class="mute">${all.length ? `${minutes(job.info.seconds)}の動画から、${all.length}${unit}見つかりました。ほかの人の${one}や、違う動きが混ざっていたら外してください。${kinds.includes("overhead") ? "スマッシュもサーブと数えているので、外してください。" : ""}` : `解析に使える${one}がありませんでした。`}</p>
        <div class="row"><div class="seg" role="group" aria-label="種類で絞る" ${kinds.length > 1 ? "" : "hidden"}>${[["", `すべて ${all.length}`], ...kinds.map((k) => [k, `${about[k].label} ${all.filter((c) => c.kind === k).length}`])].map(([k, t]) => `<button data-only="${k}" aria-pressed="${!k}">${t}</button>`).join("")}</div>
          <button class="plain" data-do="all">全部選ぶ</button><button class="plain" data-do="none">全部はずす</button>
          <span class="push small mute">生徒 ${esc(job.student)}・${day(job.date)}・${VIEW[job.view]}から・${job.hand === "left" ? "左" : "右"}利き　${job.state === "done" ? '<button class="plain small" data-do="back">結果に戻る</button>' : '<button class="plain small" data-do="form">直す</button>'}</span></div>
        <div class="grid">${all.map((c) => `<div class="stroke" data-kind="${c.kind ?? ""}"><button class="pick" data-no="${c.no}" aria-pressed="false" aria-label="${c.no}番 ${nameOf(c)}">${card(c)}<span class="no">${c.no}</span><span class="tick">${ICON.check}</span></button>
          <div class="cap"><span>${nameOf(c)}　<span class="mute">${clock(c.at)}</span></span><button class="zoom" data-zoom="${c.no}" aria-label="${c.no}番を大きく見る">${ICON.zoom}見る</button></div></div>`).join("")}</div>
        ${lost.length ? `<details><summary>使えなかった${one} ${lost.length}${unit}</summary><ul class="lost">${lost.join("")}</ul></details>` : ""}
        <p class="small mute" ${job.state === "done" ? "hidden" : ""}>${job.keen ? "感度を上げて探した結果です。" : `足りない${one}があるときは、<button class="plain small" data-do="keen">感度を上げて探し直す</button>`}</p></section>
      <section class="block"><form id="form"><div class="sets">
        ${Object.entries(about).map(([k, { domain, label }]) => {
          const refs = options.references.filter((r) => r.domain === domain && r.view === job.view && r.hand === (job.hand === "left" ? "L" : "R"));
          const on = job.choice ? job.choice.references[domain] ?? "" : refs[0]?.id;
          return refs.length ? `<fieldset data-for="${k}"><legend>${label}のお手本</legend><div class="chips">${[...refs.map((r) => [r.id, r.label]), ["", "並べない"]].map(([id, t]) => `<label class="chip"><input type="radio" name="${domain}" value="${esc(id)}" ${id === on ? "checked" : ""}><span>${esc(t)}</span></label>`).join("")}</div></fieldset>` : "";
        }).join("")}
        <fieldset><legend>次回までのテーマ（任意）</legend><select name="theme"></select>
          <p class="small mute">次に撮ったとき、これが変わったかどうかを一番に見ます</p></fieldset>
        ${options.ai ? `<fieldset><legend>AIレポート</legend><label class="row"><input type="checkbox" name="ai" ${job.choice && !job.choice.ai ? "" : "checked"}>直すところと練習メニューを書いてもらう</label>
          <textarea name="about" maxlength="300" placeholder="コーチから伝えておくこと（例：${GUIDE[job.sport].about}）。名前は書かないでください" aria-label="コーチから伝えておくこと">${esc(job.choice?.about)}</textarea></fieldset>` : ""}</div></form></section>
      <div class="go"><div><b id="count"></b><div class="small" id="kinds"></div></div><div class="small" id="cost"></div>
        <button class="main push" id="build">3Dにして解析する</button></div>`;
  },
  ready() {
    this.themed = null;
    this.tidy();
    $("build").onclick = () => {
      const f = $("form"), references = {};
      for (const { domain } of Object.values(game().kinds)) if (f[domain]?.value) references[domain] = f[domain].value;
      begin("build", { picks: [...picks], references, theme: f.theme.value, ai: !!f.ai?.checked, about: f.about?.value });
    };
  },
  /** 選んでいるものを画面に出す。動画が最初に戻らないよう、作り直さずに印だけ変える */
  tidy() {
    const { one, unit, kinds: about } = game(), n = picks.size, kind = (k) => usable().filter((c) => c.kind === k && picks.has(c.no)).length;
    const kinds = Object.keys(about).filter(kind), few = kinds.filter((k) => kind(k) < ENOUGH), theme = $("form").theme;
    if (String(kinds) !== this.themed) {                    // 種類の組が変わったときだけ。選んであるテーマは、残っていれば動かさない
      theme.innerHTML = themeOptions(kinds, this.themed === null ? job.choice?.theme : theme.value);
      this.themed = String(kinds);
    }
    for (const b of document.querySelectorAll(".pick")) b.setAttribute("aria-pressed", String(picks.has(+b.dataset.no)));
    for (const s of document.querySelectorAll(".stroke")) s.hidden = !!only && s.dataset.kind !== only;
    for (const b of document.querySelectorAll("[data-only]")) b.setAttribute("aria-pressed", String((only ?? "") === b.dataset.only));
    for (const f of document.querySelectorAll("[data-for]")) f.hidden = !kind(f.dataset.for);
    $("count").textContent = n ? `${n}${unit}を選択中` : `${one}を選んでください`;
    $("kinds").textContent = n > options.max ? `一度に解析できるのは${options.max}${unit}までです` : few.length ? `${few.map((k) => about[k].label).join("と")}は、${ENOUGH}${unit}以上あると、次回「変わったか」を判定できます` : "";
    const left = toMake(picks), dollars = left.reduce((a, c) => a + DOLLARS * framesOf(c), 0);
    $("cost").innerHTML = !n ? "" : left.length ? `約${expected(picks) / 60}分・約${dollars.toFixed(dollars < 0.1 ? 2 : 1)}ドル<br>選んだ${one}だけを、クラウド（Modal）に送ります` : "3Dは済んでいるので、すぐに終わります";
    $("build").textContent = n && !left.length ? "作り直す" : "3Dにして解析する";
    $("build").disabled = !n || n > options.max;
  },
};

function zoom(no) {
  const all = usable().filter((c) => !only || c.kind === only), i = all.findIndex((c) => c.no === no), c = all[i], box = $("player");
  const go = (k) => `<button data-zoom="${all[k]?.no ?? ""}" ${all[k] ? "" : "disabled"} aria-label="${k < i ? "前" : "次"}の${game().one}">${k < i ? ICON.back : ICON.next}</button>`;
  box.innerHTML = `<video src="${film(`clips/${c.clip}`)}" controls autoplay loop playsinline></video>
    <div class="row">${go(i - 1)}${go(i + 1)}<span><b>${c.no}番</b>　${nameOf(c)}　<span class="mute">${clock(c.at)}</span></span>
      <button class="push" data-toggle="${c.no}">${picks.has(c.no) ? "外す" : "選ぶ"}</button><button class="main" data-do="close">閉じる</button></div>`;
  if (!box.open) box.showModal();
}

// ---- 待っている間 ----------------------------------------------------------------
/** 1本のコマ数。サーブや投球は、構えから切り出すので長い。60fps より細かい動画は、60fps ほどに間引いてある */
const framesOf = (c) => (game().kinds[c.kind] ?? Object.values(game().kinds)[0]).seconds * Math.min(job.info.fps, 60);
/** 選んだもののうち、まだ3Dにしていないもの */
const toMake = (list) => job.strokes.filter((c) => new Set(list).has(c.no) && !job.made.includes(c.no));
/** ふつうにかかる秒数。探すのは動画の長さしだい、3Dは10本ずつ同時に進む（README の実測） */
function expected(list) {
  if (!list) return 10 + job.info.seconds * 0.4;
  const left = toMake(list);
  return !left.length ? 10 + 3 * [...list].length : left.length > 10 ? 480 : left.some((c) => framesOf(c) > 150) ? 360 : 300;
}

const busy = {
  html() {
    const cards = job.running === "build" ? job.strokes.filter((c) => job.choice.picks.includes(c.no)) : [];
    const stage = (key, name, more = "") => `<li data-stage="${key}"><span class="lamp">${ICON.check}</span><div>${name}${more}</div></li>`;
    return `<section class="block"><h2 tabindex="-1">${job.running === "find" ? `${game().one}を探しています` : "解析しています"}</h2>
      <p class="mute">${job.running === "find" ? `人の動き${game().sound ? "と、打球の音" : ""}を調べています。動画は Mac の外に出ていません。` : "この画面は閉じてもかまいません。一覧の「途中の動画」から戻れます。Mac は、開いたまま置いてください。"}</p>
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
    document.title = `${done}% ${job.running === "find" ? `${game().one}を探しています` : "解析しています"}`;
    if (job.running === "find") return;
    const order = ["cloud", "pages", "coach", "report"], at = order.indexOf(stage);
    for (const li of document.querySelectorAll("[data-stage]")) { const i = order.indexOf(li.dataset.stage); li.className = i < at || (i === 0 && at > 0) ? "past" : i === at ? "now" : ""; }
    $("cloud").textContent = `選んだ${game().one}を3Dにする　${at > 0 ? "" : `${Object.keys(parts).filter((no) => part(no) === 2).length}／${n || job.choice.picks.length}${game().unit}`}`;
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
    const { pages, notes } = job.result, { one, unit } = game(), link = (href, pic, title, sub) => `<li><a href="${esc(href)}">${pic}<span><b>${esc(title)}</b><span class="small mute">${esc(sub)}</span></span><span class="arrow">${ICON.next}</span></a></li>`;
    return `<section class="block"><h2 tabindex="-1">できました</h2><p class="mute">生徒 ${esc(job.student)}・${day(job.date)}</p>
        ${notes.length ? `<div class="warn">${notes.map(esc).join("<br>")}</div>` : ""}
        <ul class="made">${pages.map((p) => link(`compare.html?set=${p.name}`, `<img src="${fresh(`data/compare/${esc(p.name)}/mine_1.jpg`)}" alt="">`, `${p.title}　${p.count}${unit}を${p.ref || p.count > 1 ? "見比べる" : "見る"}`, p.ref ? `${p.ref}${p.count > 1 ? `や、本人のほかの${one}` : ""}と並べられます` : p.count > 1 ? `本人の${one}どうしを並べられます` : "映像と3Dを、いっしょに動かして見られます")).join("")}
          ${link(`report.html?student=${job.student}`, `<span class="sheet">${ICON.sheet}</span>`, "生徒に渡すレポート", "いちばん新しい日の数字と、前回との比較。印刷できます")}</ul>
        ${options.ai ? "" : '<p class="small mute" style="margin-top:14px">直すところと練習メニュー（AIレポート）は、まだ付いていません。付けるには、はじめに1回だけ準備が要ります。手順は README の「レッスンで使う」にあります。</p>'}</section>
      <section class="block row"><button data-do="choose">${one}を選び直す</button><a class="button" href="upload.html">別の動画を解析する</a><button class="plain push" data-do="remove">この動画と記録を消す</button></section>`;
  },
};

function sure() {
  const box = $("sure"), made = job.state === "done";
  box.innerHTML = `<h3>${made ? "この動画と記録を消しますか" : "この動画をやめますか"}</h3>
    <p class="small">${made ? `ここで解析した${game().one}を、${esc(job.student)} の ${day(job.date)} の記録から外し、3Dのデータも消します。ほかの動画から記録したものは残ります。元に戻せません。` : "ここに入れた写しを消します。"}元の動画は、そのまま残ります。</p>
    <div class="row"><button class="main push" data-do="really">${made ? "消す" : "やめる"}</button><button data-do="close" autofocus>戻る</button></div>`;      // Enter だけで消えないように、「戻る」を選んでおく
  box.showModal();
}

// ---- 画面を出す ------------------------------------------------------------------
function render() {
  clearTimeout(timer);
  const [at, screen] = !job ? [1, first] : job.running ? [job.running === "find" ? 2 : 3, busy] : back === "form" || (!back && job.state === "ready") ? [1, form] : back === "choose" || job.state === "found" ? [2, choose] : [4, done];
  $("steps").innerHTML = ["動画", `${options.sports[job?.sport ?? usual()].one}を選ぶ`, "解析"].map((t, i) => `<li class="${i + 1 < at ? "past" : ""}" ${i + 1 === at ? 'aria-current="step"' : ""}><i>${i + 1 < at ? "✓" : i + 1}</i>${t}</li>`).join("");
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
