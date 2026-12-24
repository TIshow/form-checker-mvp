/**
 * 画面の上に線を描き込む。画面をまたいで引ける（同じ関節どうしを結ぶ、など）。
 *
 * 線は「どの画面の、どの位置か」で覚えておき、毎回描き直す。だから窓の大きさや並べ方を
 * 変えても、線は体の同じところに付いたままになる。
 */

/**
 * @param canvas  host 全体を覆う canvas
 * @param host    画面が並んでいる要素
 * @param screens 見えている画面の要素を返す関数
 */
export function createDrawing(canvas, host, screens) {
  const ctx = canvas.getContext("2d");
  let lines = [], current = null, on = false;
  const state = { color: "#ff5a4f", straight: false };

  /** 画面の要素と、host から見た位置 */
  const boxes = () => {
    const o = host.getBoundingClientRect();
    return screens().map((el) => {
      const r = el.getBoundingClientRect();
      return { el, x: r.left - o.left, y: r.top - o.top, w: r.width, h: r.height };
    });
  };
  const near = (all, x, y) => {
    const far = (b) => Math.hypot(Math.max(b.x - x, 0, x - b.x - b.w), Math.max(b.y - y, 0, y - b.y - b.h));
    return all.reduce((a, b) => (far(b) < far(a) ? b : a));
  };

  function redraw() {
    const w = host.clientWidth, h = host.clientHeight, dpr = devicePixelRatio || 1;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.lineWidth = 4; ctx.lineCap = ctx.lineJoin = "round";
    const at = new Map(boxes().map((b) => [b.el, b]));
    for (const line of lines) {
      const pts = line.pts.map((p) => { const b = at.get(p.el); return b && [b.x + p.x * b.w, b.y + p.y * b.h]; });
      if (pts.some((p) => !p)) continue;                          // 隠れている画面に描いた線
      ctx.strokeStyle = line.color;
      ctx.beginPath(); ctx.moveTo(...pts[0]);
      for (const p of pts.length > 1 ? pts.slice(1) : pts) ctx.lineTo(...p);
      ctx.stroke();
    }
  }

  const point = (e) => {
    const o = host.getBoundingClientRect(), x = e.clientX - o.left, y = e.clientY - o.top, b = near(boxes(), x, y);
    return { el: b.el, x: (x - b.x) / b.w, y: (y - b.y) / b.h };
  };
  canvas.onpointerdown = (e) => {
    if (!on || e.button) return;
    canvas.setPointerCapture(e.pointerId);
    lines.push(current = { color: state.color, pts: [point(e)] });
    redraw(); changed();
  };
  canvas.onpointermove = (e) => {
    if (!current) return;
    if (state.straight) current.pts.length = 1;
    current.pts.push(point(e));
    redraw();
  };
  canvas.onpointerup = canvas.onpointercancel = () => { current = null; };

  let changed = () => {};
  new ResizeObserver(redraw).observe(host);
  return {
    state, redraw,
    get count() { return lines.length; },
    onChange(fn) { changed = fn; fn(); },
    enable(v) { on = v; current = null; canvas.style.pointerEvents = v ? "auto" : "none"; },
    undo() { lines.pop(); redraw(); changed(); },
    clear() { lines = []; redraw(); changed(); },
  };
}
