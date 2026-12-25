/**
 * フォームを横に並べて見比べる。
 *
 *     compare.html?set=forehand   web/data/compare/forehand/ を見せる（アップロードの画面か、tools/compare_lesson.py が作る）
 *
 * 左の枠（slots[0]）は本人の1本（打球や投球）。右の枠は、お手本か、本人のほかの1本で、並べる相手がいないときは無い。
 * 本人のものは番号 i を持つ。
 *
 * 時間は、局面（ストロークなら、引いたところ・打点・振り終わり）どうしが同時に来るように合わせる。局面の間は比例、
 * 外側は同じ秒数だけ進める。長さを合わせているので、動く速さはこの画面では比べられない。
 *
 * 揃える瞬間（打点、リリース）は set.key、「打球」「本」のような呼び方は set.one と set.unit に入っている。
 */
import * as THREE from "three";
import { BONES, createPane, linkCameras } from "./skeleton.js";
import { createSurface, unpack } from "./surface.js";
import { createDrawing } from "./drawing.js";
import { coachHtml, credit, day, esc } from "./coach.js";

const $ = (id) => document.getElementById(id);
const COLORS = ["#338ced", "#e76624"];                     // 左（生徒）、右（お手本か、本人のほかの1本）
const INKS = [["#ff5a4f", "赤"], ["#ffd23f", "黄"], ["#35d6e6", "水色"], ["#ffffff", "白"]];
const FOV = 20;                                              // 望遠ぎみにして、手前の手足が大きく見えるのを抑える
const WRIST = { L: 20, R: 21 }, ELBOW = { L: 18, R: 19 }, PELVIS = 0;
const pressed = (el, on) => el.setAttribute("aria-pressed", String(!!on));
const valueOf = (row, clip) => (clip.i == null ? row.ref : row.mine[clip.i]);

async function get(url, as = "json") {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url} がありません`);
  return r[as]();
}

// ---- データを読む --------------------------------------------------------------
async function load(name) {
  const base = `data/compare/${name}/`, opened = Date.now();                       // 作り直したページに、前の動画が出ないように
  const set = await get(base + "set.json");
  const [faces, arm] = await Promise.all([get(base + "faces.bin", "arrayBuffer"), get(base + "arm.bin", "arrayBuffer")]);
  const clip = (c, more) => ({
    ...c, ...more, video: `${base}${c.id}.mp4?v=${opened}`, thumb: `${base}${c.id}.jpg`,
    /** 3Dを読む。何度呼んでも、読むのは1回。つながらなかったときだけ、次に呼ばれたときに読み直す */
    load() {
      return this.loading ??= (async () => {
        const [d, packed] = await Promise.all([get(`${base}${c.id}.json`), get(`${base}${c.id}.bin`, "blob")]);
        Object.assign(this, { fps: d.fps, phases: d.phases, frames: d.joints.length, joints: d.joints, onVideo: d.on_video, points: await unpack(packed, arm.byteLength) });
      })().catch((e) => { this.loading = null; throw e; });
    },
  });
  const [way, words] = set.gap || [], { ref } = set, turned = [...set.mine.clips, ...(ref?.clips ?? [])].filter((c) => c.turned), wide = Math.max(...set.mine.clips.map((c) => c.video_w));
  const own = set.mine.clips.map((c, i) => clip(c, { i, wide, name: `${set.mine.label} ${c.label}` }));
  const beside = [...(ref ? ref.clips.map((c) => clip(c, { wide: c.video_w, name: ref.label })) : []), ...(own.length > 1 ? own : [])];
  return {
    ...set, heading: `${set.title}　${set.mine.label}${ref ? ` × ${ref.label}` : own.length > 1 ? `の${set.one}を見比べる` : `の${set.one}`}`,
    sub: `${day(set.date)}、${set.view}から撮影、${set.mine.clips.length}${set.unit}`,
    slots: [own, ...(beside.length ? [beside] : [])].map((clips) => ({ clips })),
    surface: { faces: new Uint16Array(faces), arm: new Uint8Array(arm) },
    gap: way && { words, values: set.rows.find((r) => r.key === way) },
    coach: await get(base + "coach.json").catch(() => null),
    about: [`スマホ1台の動画から3Dの体を推定しています（${set.method}）。横に写る動きは映像とよく合いますが、奥行きは弱いので、ほかの向きは目安として見てください。`,
      "映像で止まっている足は、3Dでも止めています。数字は、この処理をする前の値で測っています。",
      ...(set.mine.clips.some((c) => c.floor) ? ["3Dの床の傾きは、足を置いた場所から見積もったものです。"] : []),
      "体の大きさも映像からの推定で、実際の身長にかかわらず 1.7m 前後になります。高さや距離は、身長の違いを除いて比べた値と考えてください。",
      ...(turned.length ? [`${turned.map((c) => c.label).join("、")}は、反対側から撮った映像です。映像は撮ったまま、3Dは同じ向きに回して並べています。撮った側が違うと、数字にもその分のずれが混ざります。`] : []),
      ...(beside.length ? [`${set.phases.length}つの場面（${set.phases.map((p) => p.label).join("・")}）が同時に来るように、時間の長さを合わせています。だから、動く速さはこの画面では比べられません。`] : []),
      ...(ref ? [`${ref.label}の映像は、自分で見るためのものです。ほかの人の映像なら、宣伝や有料のサービスには使えません。`] : [])],
  };
}

// ---- 画面1つぶん --------------------------------------------------------------
function frameOf(slot, kind) {
  const el = document.createElement("div");
  el.className = "pane";
  el.innerHTML = `<div class="view"></div><svg class="over" aria-hidden="true"></svg>
    <div class="tag"><i style="background:${slot.color}"></i><b></b><span>${kind}</span></div><div class="foot" hidden></div>`;
  return { el, view: el.querySelector(".view"), over: el.querySelector(".over"), name: el.querySelector(".tag b"), about: el.querySelector(".tag span"), foot: el.querySelector(".foot") };
}

/**
 * 映像。3Dのコマ番号に合わせて、止めた動画の位置を動かす（再生はしない。3Dとずれていくため）。
 * 1本に1つ video を作って取っておくので、見る1本を替えてもすぐ出る。
 */
function videoPane(slot) {
  const pane = frameOf(slot, "映像"), made = new Map();
  let now = null;
  const seek = (m) => {
    if (m.busy || !m.ready || m.shown === m.want) return;
    const f = m.want, t = (f + 0.5) / m.clip.fps;
    const done = () => { m.busy = false; m.shown = f; if (m === now) reveal(); seek(m); };
    if (Math.abs(m.video.currentTime - t) < 1e-4) return done();
    m.busy = true;
    m.video.onseeked = done;
    m.video.currentTime = t;
  };
  const reveal = () => { for (const m of made.values()) m.video.classList.toggle("off", m !== now); };
  return Object.assign(pane, {
    kind: "video",
    busy: () => !!now && (now.busy || !now.ready),
    prepare(clip) {
      if (made.has(clip)) return made.get(clip);
      const video = Object.assign(document.createElement("video"), { muted: true, playsInline: true, preload: "auto", src: clip.video, className: "off" });
      const m = { video, clip, want: 0, shown: -1, busy: false, ready: false };
      video.onloadeddata = () => { m.ready = true; seek(m); };
      pane.view.append(video);
      made.set(clip, m);
      return m;
    },
    show(clip, f) {
      pane.el.style.setProperty("--w", clip.wide);
      now = this.prepare(clip); now.want = f; if (now.shown === f) reveal(); seek(now);
    },
    /** 関節の、この画面の中での位置 [px] */
    at: (clip, f, j) => { const [x, y] = clip.onVideo[f][j]; return [x * pane.el.clientWidth, y * pane.el.clientHeight]; },
  });
}

function bodyPane(slot, set) {
  const pane = frameOf(slot, "3D");
  pane.el.style.setProperty("--w", set.scene.body_w);
  const p = createPane(pane.view, slot.color, FOV);
  const surface = createSurface(set.surface.faces, set.surface.arm, slot.color);
  // 床と影。足が着いているか浮いているかは、影との間で分かる。マウンドでは、床ごと傾ける
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(7, 7), new THREE.MeshStandardMaterial({ color: 0x3a4a43, roughness: 1 })), ground = new THREE.Group();
  floor.rotation.x = -Math.PI / 2; floor.position.y = -0.004; floor.receiveShadow = true;
  ground.add(floor, new THREE.GridHelper(4, 8, 0x333a44, 0x222831));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2), box = sun.shadow.camera;
  sun.position.set(-1.6, 5, 2.6); sun.castShadow = surface.mesh.castShadow = true;
  [box.left, box.right, box.top, box.bottom, box.near, box.far] = [-2, 2, 2, -2, 1, 10];
  sun.shadow.mapSize.set(2048, 2048); sun.shadow.radius = 3; sun.shadow.bias = -0.0008;
  p.renderer.shadowMap.enabled = true; p.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  p.scene.add(surface.mesh, ground, sun, sun.target);
  const v = new THREE.Vector3(), free = set.scene.follow ? set.scene.body_w / 2 - 0.7 : Infinity;      // 腰が真ん中からこの距離 [m] までは、枠の中を動く
  return Object.assign(pane, {
    kind: "body", camera: p.camera, controls: p.controls, setOrbit: p.setOrbit, render: p.render,
    /** skin なら体の表面、そうでなければ骨格を出す */
    show(clip, f, skin) {
      const J = clip.joints[f], [x, , z] = J[PELVIS], far = Math.hypot(x, z), over = far > free ? 1 - free / far : 0;
      p.scene.position.set(-x * over, 0, -z * over);           // 走り込みや走り抜けは、床ごとずらして追う。カメラは2人で共有している
      const [high, tilt] = clip.floor ?? [0, 0];
      ground.position.y = high; ground.rotation.z = Math.atan(tilt);
      surface.mesh.visible = skin; p.skel.visible = !skin;
      if (skin) surface.setFrame(clip.points, f); else p.setFrame(J);
    },
    at: (clip, f, j, [dx, dy, dz] = [0, 0, 0]) => {
      const [x, y, z] = clip.joints[f][j];
      v.set(x + dx, y + dy, z + dz).add(p.scene.position).project(p.camera);
      return [(v.x + 1) / 2 * pane.el.clientWidth, (1 - v.y) / 2 * pane.el.clientHeight];
    },
  });
}

// ---- 時間を合わせる ------------------------------------------------------------
/** from の f コマ目と同じ場面が、to の何コマ目か（小数のまま） */
function follow(from, to, f, keys) {
  const marks = [];
  for (const k of keys) {                                     // 順番が崩れている局面は、合わせる目印に使わない
    const m = [from.phases[k], to.phases[k]], last = marks.at(-1);
    if (!last || (m[0] > last[0] && m[1] > last[1])) marks.push(m);
  }
  const [a, b] = [marks[0], marks.at(-1)];
  if (f <= a[0]) return a[1] + (f - a[0]) / from.fps * to.fps;
  if (f >= b[0]) return b[1] + (f - b[0]) / from.fps * to.fps;
  const i = marks.findIndex((m) => m[0] > f);
  const [p, q] = [marks[i - 1], marks[i]];
  return p[1] + (f - p[0]) / (q[0] - p[0]) * (q[1] - p[1]);
}

// ---- 数字 ---------------------------------------------------------------------
/** 打点の地図。横が腰からの前後、縦が足からの高さ（cm）。人の線は、いま選んでいる1本の打点の姿勢 */
function contactMap(set) {
  const x = set.gap?.values, y = set.rows.find((r) => r.key === "contact_height_cm");
  if (!x || !y) return null;
  const words = esc(set.gap.words), way = Math.sign(set.viewpoints.map(([, from]) => from[0]).find(Boolean));     // 画面の右が、測った向き（ネット側か、打つ側）なら 1
  const pts = [...set.mine.clips.map((c, i) => ({ i, name: c.label, x: x.mine[i], y: y.mine[i] })), { name: set.ref?.label, x: x.ref, y: y.ref }].filter((p) => p.x != null && p.y != null);
  // 低い球ほど前で打つので、点は右下がりに並ぶ。番号は、空いている右上に書く
  const label = (p) => p.i == null ? `<text x="${p.x - 7}" y="${-p.y + 2.4}" text-anchor="end">${esc(p.name)}</text>`
    : `<text x="${p.x + 4.6}" y="${-p.y - 4}">${p.i + 1}</text>`;
  const right = Math.max(70, ...pts.map((p) => p.x + 14)), lines = [50, 100, 150];
  const html = `<figure class="map"><svg viewBox="-78 -186 ${right + 80} 206" role="img" aria-label="打点の位置。${pts.map((p) => `${esc(p.name)}は${words}${Math.round(p.x)}cm、高さ${Math.round(p.y)}cm`).join("。")}">
    ${lines.map((v) => `<line x1="-60" y1="${-v}" x2="${right}" y2="${-v}" class="grid"/><text x="-63" y="${-v + 3}" class="tick" text-anchor="end">${v}</text>`).join("")}
    <line x1="-60" y1="0" x2="${right}" y2="0" class="floor"/><line x1="0" y1="0" x2="0" y2="-178" class="grid dash"/>
    ${[0, 20, 40, 60].map((v) => `<text x="${v}" y="13" class="tick" text-anchor="middle">${v || "腰"}</text>`).join("")}
    <g id="figure"></g>
    ${pts.map((p) => p.i == null ? `<rect x="${p.x - 4}" y="${-p.y - 4}" width="8" height="8" rx="1.2" transform="rotate(45 ${p.x} ${-p.y})" class="gemmark"><title>${esc(p.name)} ${words}${Math.round(p.x)}cm、高さ${Math.round(p.y)}cm</title></rect>`
      : `<g class="pt" data-pick="${p.i}" tabindex="0" role="button" aria-label="${esc(p.name)}を見る"><circle cx="${p.x}" cy="${-p.y}" r="9" fill="transparent"/><circle cx="${p.x}" cy="${-p.y}" r="4.4" class="ptmark"/><title>${esc(p.name)} ${words}${Math.round(p.x)}cm、高さ${Math.round(p.y)}cm</title></g>`).join("")}
    ${pts.map(label).join("")}</svg>
    <figcaption>打点の位置（cm）。右が${set.gap.words.includes("前") ? "ネット側" : "打つ側"}、縦は足からの高さ</figcaption></figure>`;
  const figure = (clip) => {
    const J = clip.joints[clip.phases[set.key]], low = Math.min(...[7, 8, 10, 11].map((j) => J[j][1])), at = (j) => [(J[j][0] - J[PELVIS][0]) * 100 * way, -(J[j][1] - low) * 100];
    return BONES.map(([a, b]) => { const [p, q] = [at(a), at(b)]; return `<line x1="${p[0].toFixed(1)}" y1="${p[1].toFixed(1)}" x2="${q[0].toFixed(1)}" y2="${q[1].toFixed(1)}" class="stick"/>`; }).join("")
      + `<circle cx="${at(15)[0].toFixed(1)}" cy="${(at(15)[1] - 6).toFixed(1)}" r="8" class="stick"/>`;
  };
  return { html, figure };
}

function numbersHtml(set, map) {
  const own = set.slots[0].clips, many = own.length > 1, { ref } = set;
  const show = (r, v) => (v == null ? "—" : v.toFixed(r.digits));
  const unit = (r) => (r.unit === "°" ? "°" : ` ${r.unit}`);
  const val = (r, v) => `<span class="val">${show(r, v)}${v == null ? "" : r.unit === "°" ? "°" : `<small>${unit(r)}</small>`}</span>`;
  const rows = set.rows.map((r) => {
    const got = r.mine.filter((v) => v != null), all = [...got, ...(r.ref == null ? [] : [r.ref])];
    const lo = Math.min(...all), hi = Math.max(...all), x = (v) => (hi > lo ? (v - lo) / (hi - lo) * 100 : 50).toFixed(2);
    const range = got.length > 1 ? `${show(r, Math.min(...got))}〜${show(r, Math.max(...got))}` : "—";
    return `<div class="row"><span>${esc(r.label)}<br><span class="small mute">${esc(r.note)}</span></span>
      ${!many ? "" : `<div class="strip">${r.mine.map((v, i) => v == null ? "" : `<button data-pick="${i}" aria-pressed="false" style="left:${x(v)}%" data-tip="${esc(own[i].label)} ${show(r, v)}${unit(r)}" aria-label="${esc(own[i].label)} ${show(r, v)}${unit(r)}"><i class="dot"></i></button>`).join("")}
        ${r.ref == null ? "" : `<span style="left:${x(r.ref)}%" data-tip="${esc(ref.label)} ${show(r, r.ref)}${unit(r)}"><i class="gem"></i></span>`}</div><span class="val range">${range}</span>`}<span data-row="${esc(r.key)}" data-slot="0"></span><span data-row="${esc(r.key)}" data-slot="1"></span></div>`;
  }).join("");
  const table = !many ? "" : `<details><summary>1${set.unit}ずつの数字を表で見る</summary><div class="scroll"><table><thead><tr><th>項目</th>${own.map((c) => `<th>${esc(c.label)}</th>`).join("")}${ref ? `<th>${esc(ref.label)}</th>` : ""}</tr></thead><tbody>
    ${set.rows.map((r) => `<tr><th scope="row">${esc(r.label)}${r.unit ? `（${esc(r.unit)}）` : ""}</th>${r.mine.map((v) => `<td>${show(r, v)}</td>`).join("")}${ref ? `<td>${show(r, r.ref)}</td>` : ""}</tr>`).join("")}</tbody></table></div></details>`;
  return { val, html: `<h2>${set.slots.length > 1 ? "数字で比べる" : "測った数字"}</h2>
    ${!many ? "" : `<p class="legend"><span><i class="dot"></i>${esc(set.mine.label)}（1${set.unit}ずつ。押すと、その1${set.unit}に切り替わります）</span><span id="ring"><i class="dot beside"></i>右に並べている1${set.unit}</span>${ref ? `<span><i class="gem"></i>${esc(ref.label)}（1${set.unit}だけの値。平均でも正解でもありません）</span>` : ""}</p>`}
    <div class="split">${map?.html ?? ""}<div class="rows${many ? "" : " few"}"><div class="row head"><span></span>${many ? `<span></span><span class="val range">${own.length}${set.unit}の幅</span>` : ""}<span class="val" data-head="0"></span><span class="val" data-head="1"></span></div>${rows}</div></div>${table}` };
}

// ---- 全体 ---------------------------------------------------------------------
async function main() {
  const name = new URLSearchParams(location.search).get("set") ?? "";
  if (!/^[A-Za-z0-9_-]+$/.test(name)) throw new Error("見るページが選ばれていません。一覧から開いてください");
  const set = await load(name);
  const { slots } = set, keys = set.phases.map((p) => p.key), phaseLabel = Object.fromEntries(set.phases.map((p) => [p.key, p.label]));
  const [mine, other] = slots;                               // other は、並べる相手がいなければ undefined
  slots.forEach((s, i) => { s.color = COLORS[i]; s.clip = s.clips.find((c) => !i || c !== mine.clip); s.f = 0; s.part = 0; });

  document.title = set.heading;
  $("title").textContent = set.heading;
  $("sub").textContent = set.sub;
  $("links").innerHTML = `<a href="report.html?student=${esc(set.student)}">生徒に渡すレポート</a>　<a href="./">一覧</a>`;
  $("about").innerHTML = [...set.about.map(esc), credit(set.method)].filter(Boolean).map((t) => `<p>${t}</p>`).join("");
  await Promise.all(slots.map((s) => s.clip.load()));
  $("stage").hidden = false;

  // ---- 画面を並べる ----
  const host = $("panes"), H = set.scene.below + set.scene.above;
  for (const s of slots) { s.video = videoPane(s); s.body = bodyPane(s, set); s.panes = [s.video, s.body]; }
  const metres = (k) => slots.reduce((a, s) => a + (k === "video" ? s.clip.wide : set.scene.body_w), 0);
  for (const k of ["video", "body"]) {
    const row = document.createElement("div");
    row.className = "pair"; row.dataset.kind = k;
    row.append(...slots.map((s) => s[k].el));
    host.insertBefore(row, $("draw"));
  }
  host.style.setProperty("--h", H);
  const state = { mode: "both", skin: true, bones: false, playing: false, apart: false, speed: 0.25, pen: false };
  let dirty = true;

  const kinds = () => ["video", "body"].filter((k) => state.mode === "both" || state.mode === k);
  const visible = () => slots.flatMap((s) => kinds().map((k) => s[k]));
  const draw = createDrawing($("draw"), host, () => visible().map((p) => p.el));

  function setMode(mode) {
    state.mode = mode;
    const on = kinds();
    for (const el of host.querySelectorAll(".pair")) el.hidden = !on.includes(el.dataset.kind);
    for (const b of $("modes").children) pressed(b, b.dataset.mode === mode);
    $("views").hidden = $("body").hidden = !on.includes("body");
    $("bones").hidden = !on.includes("video");
    layout(); refresh();
  }
  /** 1m を何 px で描くか。横一列と2段のうち、大きく見えるほうにする。再生のボタンまでが1画面に入る高さに収める */
  function layout() {
    const shown = kinds().map(metres);
    const space = $("stage").clientWidth - 2 * parseFloat(getComputedStyle($("stage")).paddingLeft), tall = Math.max(300, innerHeight - 350), gap = 8;
    const one = Math.min((space - (slots.length * shown.length - 1) * gap) / shown.reduce((a, b) => a + b), tall / H);
    const two = shown.length > 1 ? Math.min((space - (slots.length - 1) * gap) / Math.max(...shown), (tall - gap) / 2 / H) : 0;
    host.classList.toggle("stack", two > one);
    host.style.setProperty("--px", `${Math.max(one, two).toFixed(2)}px`);
    draw.redraw();
    dirty = true;
  }

  // ---- 3Dを見る向き ----
  const target = new THREE.Vector3(0, H / 2 - set.scene.below, 0), far = H / 2 / Math.tan(FOV / 2 * Math.PI / 180);
  function lookFrom(i) {
    const [, from] = set.viewpoints[i], dir = new THREE.Vector3(...from);
    if (from[1] === 1) dir.z += 0.001; else dir.y += 0.06;       // 真上は少しだけ手前へ。ほかは、床が見えるように少し上から
    dir.normalize().multiplyScalar(far);
    for (const s of slots) {
      s.body.controls.target.copy(target);
      s.body.camera.position.copy(target).add(dir);
      s.body.controls.update();
    }
    [...$("views").children].forEach((b, k) => pressed(b, k === i));
    rough(i > 0);
  }
  /** 撮影と違う向きから見ているときは、奥行きが推定であることを画面の中に書く */
  function rough(on) {
    for (const s of slots) { s.body.foot.textContent = "奥行きは推定なので目安"; s.body.foot.hidden = !on; }
    dirty = true;
  }
  linkCameras(slots.map((s) => s.body));
  for (const s of slots) {
    s.body.controls.addEventListener("change", () => { dirty = true; });
    s.body.controls.addEventListener("start", () => { for (const b of $("views").children) pressed(b, false); rough(true); });
  }

  // ---- 映像と3Dの上に重ねる線 ----
  const gapAt = (s) => set.gap && s.f === s.clip.phases[set.key] && valueOf(set.gap.values, s.clip);
  function overlay(s, p) {
    const line = (a, b, cls, color) => `<line x1="${a[0].toFixed(1)}" y1="${a[1].toFixed(1)}" x2="${b[0].toFixed(1)}" y2="${b[1].toFixed(1)}" class="${cls}"${color ? ` style="stroke:${color}"` : ""}/>`;
    let out = "";
    const at = (j, ...rest) => p.at(s.clip, s.f, j, ...rest);
    if (state.bones && p.kind === "video") {
      const arm = [ELBOW[set.hand], WRIST[set.hand], WRIST[set.hand] + 2];
      out += BONES.map(([a, b]) => line(at(a), at(b), arm.includes(a) ? "bone hand" : "bone", arm.includes(a) ? s.color : "")).join("");
    }
    const gap = gapAt(s);
    if (gap != null && gap !== false) {
      // 腰から真下と真上への線と、そこから手首までの距離。測ったのと同じ、画面の横方向
      const w = at(WRIST[set.hand]);
      let hip, top, foot;
      if (p.kind === "video") {
        hip = at(PELVIS); top = [hip[0], w[1]]; foot = [hip[0], p.el.clientHeight * (1 - set.scene.below / H)];
      } else {
        const J = s.clip.joints[s.f], [h, k] = [J[PELVIS], J[WRIST[set.hand]]];
        top = p.at(s.clip, s.f, PELVIS, [0, k[1] - h[1], k[2] - h[2]]); foot = p.at(s.clip, s.f, PELVIS, [0, -h[1], 0]); hip = at(PELVIS);
      }
      const up = Math.min(top[1], hip[1]), seen = Math.hypot(w[0] - top[0], w[1] - top[1]) / (gap / 100 * p.el.clientHeight / H);
      if (seen > 0.6) out += line([hip[0], up], foot, "plumb") + line(top, w, "reach", s.color)
        + `<circle cx="${w[0].toFixed(1)}" cy="${w[1].toFixed(1)}" r="5" style="fill:${s.color};stroke:#fff;stroke-width:2"/>`
        + `<text x="${((top[0] + w[0]) / 2).toFixed(1)}" y="${(Math.min(top[1], w[1]) - 12).toFixed(1)}">${p.el.clientWidth < 190 ? "" : `${esc(set.gap.words)} `}${gap.toFixed(set.gap.values.digits)}cm</text>`;
    }
    p.over.innerHTML = out;
  }

  // ---- コマを動かす ----
  const inside = (s, f) => Math.max(0, Math.min(s.clip.frames - 1, Math.round(f)));
  const moment = (s) => {
    const d = (s.f - s.clip.phases[set.key]) / s.clip.fps;
    return d ? `${phaseLabel[set.key]}の ${Math.abs(d).toFixed(2)}秒${d < 0 ? "前" : "後"}` : "";
  };
  function refresh() {
    for (const s of slots) for (const p of visible()) if (s.panes.includes(p)) p.show(s.clip, s.f, state.skin);
    for (const s of slots) {
      if (s.scrub) s.scrub.value = s.f;
      s.video.foot.textContent = "映像はここまで"; s.video.foot.hidden = !s.ended;
    }
    const here = keys.find((k) => mine.f === mine.clip.phases[k]);
    for (const b of $("phases").children) pressed(b, b.dataset.key === here);
    $("now").textContent = moment(mine);
    dirty = true;
  }
  /** 左を f コマ目へ。別々に動かすとき以外は、右も同じ場面へ動く */
  function move(f, s = mine) {
    s.f = inside(s, f); s.ended = false;
    if (other && !state.apart) {
      const t = follow(mine.clip, other.clip, mine.f, keys);
      other.f = inside(other, t); other.ended = t < -0.5 || t > other.clip.frames - 0.5;
    }
    refresh();
  }
  const jump = (key) => { stop(); if (state.apart) { other.f = other.clip.phases[key]; other.ended = false; } move(mine.clip.phases[key]); };
  const ICON = { play: '<svg class="ic"><path d="M5 3l10 6-10 6z"/></svg>再生', pause: '<svg class="ic"><path d="M4 3h4v12H4zM10 3h4v12h-4z"/></svg>止める' };
  function run(on) { state.playing = on; $("play").innerHTML = on ? ICON.pause : ICON.play; }
  const stop = () => run(false);
  const step = (n) => { stop(); if (state.apart) other.f = inside(other, other.f + n); move(mine.f + n); };

  // ---- 見る1本を選ぶ ----
  const map = contactMap(set), numbers = numbersHtml(set, map);
  function choose() {
    for (const b of document.querySelectorAll("[data-pick]")) { pressed(b, +b.dataset.pick === mine.clip.i); b.classList.toggle("beside", +b.dataset.pick === other?.clip.i); }
    for (const s of slots) {
      for (const p of s.panes) p.name.textContent = s.clip.name;
      s.video.about.textContent = s.clip.turned ? "映像（反対側から撮影）" : "映像";
    }
    if (map) $("figure").innerHTML = map.figure(mine.clip);
    for (const [i, s] of slots.entries()) {
      document.querySelector(`[data-head="${i}"]`).textContent = s.clip.label;
      for (const el of document.querySelectorAll(`[data-slot="${i}"]`)) { const r = set.rows.find((x) => x.key === el.dataset.row); el.innerHTML = numbers.val(r, valueOf(r, s.clip)); }
    }
    if ($("ring")) $("ring").hidden = other?.clip.i == null;
    for (const o of $("beside").options) { o.selected = other.clips[o.value] === other.clip; o.disabled = other.clips[o.value] === mine.clip; }
    layout(); tracks();
  }
  /** 枠 s の1本を替える。今見ている場面は、そのまま */
  function put(s, next) {
    const f = follow(s.clip, next, s.f, keys);
    s.clip = next; s.f = inside(s, f);
  }
  let asked = 0;
  /** next を読んでから、show で画面を替える。読んでいる間にほかの1本が選ばれたら、何もしない（最後に選んだものを出す） */
  async function change(next, show) {
    const turn = ++asked;
    try { await next.load(); } catch { return turn === asked && $("now").replaceChildren(`${next.label}を読み込めませんでした。もう一度選んでください`); }
    if (turn === asked) show();
  }
  const pick = (i, key = null) => change(mine.clips[i], () => {
    const next = mine.clips[i], now = mine.clip;
    if (next !== now) {
      if (next === other?.clip) put(other, now);                 // 右にあった1本を選んだら、入れ替える
      put(mine, next);
      choose();
    }
    if (key) jump(key); else move(mine.f);
  });

  // ---- 部品 ----
  function tracks() {
    $("tracks").innerHTML = "";
    for (const s of state.apart ? slots : [mine]) {
      const n = s.clip.frames - 1, at = (f) => `calc(9px + (100% - 18px) * ${f / n})`;
      const el = document.createElement("div");
      el.className = "track";
      el.innerHTML = `${state.apart ? `<b><i style="background:${s.color}"></i>${esc(s.clip.name)}</b>` : ""}<div class="rail">
        ${keys.map((k) => `<i class="${k === set.key ? "hit" : ""}" style="left:${at(s.clip.phases[k])}"></i>`).join("")}
        <input type="range" min="0" max="${n}" value="${s.f}" aria-label="${esc(s.clip.name)}のコマ"></div>`;
      s.scrub = el.querySelector("input");
      s.scrub.oninput = () => { stop(); move(+s.scrub.value, s); };
      $("tracks").append(el);
    }
    if (other && !state.apart) other.scrub = null;
  }
  if (mine.clips.length > 1) {
    $("picker").innerHTML = mine.clips.map((c, i) => `<button data-pick="${i}" aria-pressed="false" aria-label="${esc(c.label)}"><img src="${esc(c.thumb)}" alt=""><span>${esc(c.label)}</span></button>`).join("");
  } else $("picker").hidden = true;
  $("apart").hidden = !other;
  $("beside").parentElement.hidden = !(other?.clips.length > 1);
  if (other) $("beside").innerHTML = other.clips.map((c, i) => `<option value="${i}">${esc(c.label)}</option>`).join("");
  $("beside").onchange = () => { const next = other.clips[$("beside").value]; change(next, () => { put(other, next); choose(); move(mine.f); }); };
  $("modes").innerHTML = [["both", "映像と3D"], ["video", "映像"], ["body", "3D"]].map(([k, t]) => `<button data-mode="${k}">${t}</button>`).join("");
  $("views").innerHTML = set.viewpoints.map(([t], i) => `<button data-view="${i}">${esc(t)}${i ? "" : `（${set.ref?.clips[0].turned ? `${esc(set.mine.label)}の` : ""}撮影と同じ）`}</button>`).join("");
  $("phases").innerHTML = set.phases.map((p) => `<button data-key="${esc(p.key)}">${esc(p.label)}</button>`).join("");
  $("inks").innerHTML = INKS.map(([c, t], i) => `<button class="ink" data-ink="${c}" aria-label="${t}" aria-pressed="${i === 0}"><i style="background:${c}"></i></button>`).join("");
  $("numbers").innerHTML = numbers.html; $("numbers").hidden = false;
  if (set.coach) $("coach").innerHTML = `<h2>AIレポート</h2><p class="by">測った数字と論文だけを渡して、AIに書かせた文章です。最後はコーチが確かめてください。</p>${coachHtml(set.coach, (list) => list.length ? `<div class="see">${list.map((s) =>
    `<button data-stroke="${s.stroke}" data-phase="${esc(s.phase)}">${s.stroke}${set.unit}目の${esc(phaseLabel[s.phase])}を見る</button>`).join("")}</div>` : "")}`;
  else $("coach").innerHTML = `<h2>AIレポート</h2><p class="mute">直すところと練習メニューは、まだ付いていません。はじめに1回だけ準備をすると、付けられます（README の「レッスンで使う」）。<br><code>python tools/coach.py --compare ${esc(name)}</code></p>`;
  $("coach").hidden = false;

  document.addEventListener("click", (e) => {
    const b = e.target.closest("button, .pt");
    if (!b) return;
    const d = b.dataset;
    if (d.pick) pick(+d.pick);
    if (d.mode) setMode(d.mode);
    if (d.view) lookFrom(+d.view);
    if (d.key) jump(d.key);
    if (d.stroke) { pick(+d.stroke - 1, d.phase); $("stage").scrollIntoView({ behavior: "smooth", block: "start" }); }
    if (d.ink) { draw.state.color = d.ink; for (const x of $("inks").children) pressed(x, x === b); }
  });
  $("play").onclick = () => run(!state.playing);
  $("back").onclick = () => step(-1);
  $("next").onclick = () => step(1);
  $("speed").onchange = () => { state.speed = +$("speed").value; };
  $("apart").onclick = () => { state.apart = !state.apart; pressed($("apart"), state.apart); tracks(); move(mine.f); };
  $("bones").onclick = () => { state.bones = !state.bones; pressed($("bones"), state.bones); dirty = true; };
  $("body").onclick = () => { state.skin = !state.skin; pressed($("body"), !state.skin); refresh(); };
  const setPen = (on) => {
    state.pen = on; pressed($("pen"), on); $("pens").hidden = !on; draw.enable(on);
    for (const s of slots) s.body.setOrbit(!on);
  };
  $("pen").onclick = () => setPen(!state.pen);
  for (const [id, v] of [["free", false], ["straight", true]]) $(id).onclick = () => { draw.state.straight = v; pressed($("free"), !v); pressed($("straight"), v); };
  $("undo").onclick = draw.undo;
  $("clear").onclick = draw.clear;
  draw.onChange(() => { $("undo").disabled = $("clear").disabled = !draw.count; });
  document.addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey || e.target.closest("input, select, textarea, summary")) return;
    const n = +e.key - 1;
    if (e.target.closest(".pt") && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); pick(+e.target.closest(".pt").dataset.pick); }
    else if (e.key === " " && !e.target.closest("button")) { e.preventDefault(); run(!state.playing); }
    else if (e.key === "ArrowLeft") step(-1);
    else if (e.key === "ArrowRight") step(1);
    else if (keys[n]) jump(keys[n]);
  });

  run(false);
  choose();
  setMode(state.mode);
  lookFrom(0);
  jump(set.key);
  new ResizeObserver(layout).observe($("stage"));
  addEventListener("resize", layout);

  // ---- 再生 ----
  let prev = 0, waited = 0;
  function tick(now) {
    const dt = Math.min((now - prev) / 1000, 0.1);
    prev = now;
    // 動画の頭出しが終わるまで、次のコマへ進まない。3Dだけが先に行くのを防ぐ。待った分は、まとめて進める
    waited = visible().some((p) => p.busy?.()) ? waited + dt : 0;
    if (state.playing) {
      for (const s of state.apart ? slots : [mine]) {
        s.part += dt * s.clip.fps * state.speed;
        const n = waited && waited < 0.3 ? 0 : Math.floor(s.part);
        s.part -= n;
        if (n) move((s.f + n) % s.clip.frames, s);
      }
    }
    if (dirty) {
      dirty = false;
      for (const s of slots) for (const p of s.panes) if (visible().includes(p)) { p.render?.(); overlay(s, p); }
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);

  // 残りは、見ている間に読んでおく。選んだときにすぐ出る
  for (const c of mine.clips) await c.load().then(() => mine.video.prepare(c), () => {});       // 読めなければ、選んだときに読み直す
}

main().catch((e) => {
  console.error(e);
  $("notice").innerHTML = `<div class="warn"><b>表示できません</b><br>${esc(e.message)}<br><span class="small">データの作り方は web/README.md にあります。</span></div>`;
});
