/**
 * AIレポート（tools/coach.py が書く coach.json）を HTML にする。
 * 比較ページ（compare.html）と、生徒に渡すレポート（report.html）が共有する。見出しと見た目は、各ページで決める。
 */
export const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
/** 骨格の出どころ。CC BY 4.0 の条件なので、GVHMR を使った結果を出すページから消さないこと（core/body.py） */
export const credit = (method) => (method.includes("GVHMR") ? `骨格の基準に <a href="https://smpl-x.is.tue.mpg.de/bodylicense.html">SMPL-X Body</a>（courtesy of the Max Planck Institute for Intelligent Systems、<a href="https://creativecommons.org/licenses/by/4.0/deed.ja">CC BY 4.0</a>）を、本人の体に合わせて変えて使っています。` : "");
export const day = (s) => { const [y, m, d] = s.split("-"); return `${+y}年${+m}月${+d}日`; };

/** 裏づけの論文。無ければ空 */
function source(c, id) {
  const s = c.sources.find((x) => x.id === id);
  return s ? `${esc(s.claim)}（<a href="${esc(s.url)}" target="_blank" rel="noopener">${esc(s.short)}</a>）` : "";
}

/**
 * @param c   coach.json
 * @param see 文章が指している場面 [{stroke: 5, phase: "contact"}, …] を、ボタンや図にする関数
 */
export function coachHtml(c, see) {
  const based = (id) => { const s = source(c, id); return s ? `<p class="basis">研究では：${s}</p>` : ""; };
  const items = (list) => list.map((x) => `<li><b>${esc(x.title)}</b>${esc(x.text)}${based(x.evidence)}${see(x.see)}</li>`).join("");
  return `<p class="lead">${esc(c.summary)}</p>
    <div class="two">
      <div class="main"><p class="kind">いちばん直したいところ</p><h4>${esc(c.main.title)}</h4><p>${esc(c.main.text)}</p><p>${esc(c.main.why)}</p>${based(c.main.evidence)}${see(c.main.see)}</div>
      <div class="good"><p class="kind">良いところ</p><ul>${items(c.strengths)}</ul></div>
    </div>
    <div class="part practice"><h3>練習メニュー</h3><ol class="menu">${c.practice.map((p) => `<li><h4>${esc(p.title)}</h4><p>${esc(p.aim)}</p>
      <ol>${p.steps.map((s) => `<li>${esc(s)}</li>`).join("")}</ol>
      <dl><dt>回数</dt><dd>${esc(p.amount)}</dd><dt>できた目安</dt><dd>${esc(p.check)}</dd></dl>${based(p.evidence) ||
        `<p class="basis">コーチの間でよく使われる練習です。効果を確かめた研究は、調べた範囲では見つかっていません。</p>`}</li>`).join("")}</ol></div>
    <div class="part"><h3>次に撮るとき</h3><p>${esc(c.next)}</p></div>
    ${c.compared?.length ? `<div class="part"><h3>${esc(c.reference)}と並べて見ると（参考）</h3><p class="by">違いは、間違いではありません。1本だけの値なので、目標の数字にはしないでください。</p><ul class="beside">${items(c.compared)}</ul></div>` : ""}
    <p class="by part">${day(c.generated_at)}に ${esc(c.generated_by)} が作成</p>`;
}
