// Streamlit can run this script before it attaches the HTML, so wait for the elements first.
// Never write anything tag-like (a "less than" sign followed by a letter or "/") in this file:
// Streamlit's sanitiser deletes any script whose text looks like markup. tests/test_app.py checks.
(function waitForShop(tries = 0) {
  const root = document.getElementById("rs-shop");
  if (!root || !document.getElementById("rs-data")) {
    if (tries < 200) requestAnimationFrame(() => waitForShop(tries + 1));
    return;
  }
  if (root.dataset.ready) return;
  root.dataset.ready = "1";
  initShop();
})();

function initShop() {
  const data = JSON.parse(document.getElementById("rs-data").textContent);
  const reduce = matchMedia("(prefers-reduced-motion: reduce)");
  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  };
  const short = (t, n) => (t.length > n ? t.slice(0, n - 1).trimEnd() + "…" : t);
  const clamp01 = (t) => Math.max(0, Math.min(1, t));
  const easeIO = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
  const hash = (i) => {
    let x = Math.imul(i + 1, 2654435761);
    x ^= x >>> 13;
    x = Math.imul(x, 0x5bd1e995);
    return (x ^ (x >>> 15)) >>> 0;
  };

  const shoppers = data.shoppers;
  const withHits = shoppers.map((s, i) => [s, i]).filter(([s]) => s.recs.some((r) => r.bought)).map(([, i]) => i);
  const state = { pos: 0, onlyHits: false };
  $("rs-hit-count").textContent = withHits.length;

  /* ---------- The shelves (canvas) ---------- */
  const GAMES = ["#8c3b2e", "#2c3e63", "#2f5a45", "#b08a2e", "#5b3a52", "#d9cdb4", "#26282b", "#7a5230", "#3f6b7a", "#a14f3a"];
  const GEAR = ["#6f7479", "#4a4f55", "#9aa0a5", "#3b4a5a", "#585248", "#2e3236"];
  const colour = (game, h) => (game ? GAMES[h % GAMES.length] : GEAR[h % GEAR.length]);
  const H = 440, SHELF_H = 96, PLANK = 9, TOP = 16, ROWS = 3, PER_ROW = 120, SPEED = [11, 7, 14];
  const N_CART = 150, N_TASTE = 100, GAP = 8;
  const LAUNCH = 200, FLY = 650, GLOW_AT = 1850, STAND_AT = 1900, FRAME_MS = 1000 / 30;
  const shelfY = (r) => TOP + r * (SHELF_H + PLANK) + SHELF_H; // the top of plank r, where boxes stand
  const cartY = shelfY(ROWS - 1) + PLANK + 75;

  const cv = $("rs-wall"), ctx = cv.getContext("2d"), tip = $("rs-tip");
  let W = 0, dpr = 0, back = null;
  const rows = Array.from({ length: ROWS }, (_, r) => {
    let x = 0;
    const spines = data.shelf.slice(r * PER_ROW, (r + 1) * PER_ROW).map((it, k) => {
      const h = hash(r * 1000 + k);
      const sp = { it, x, w: 10 + (h % 13), h: 62 + ((h >>> 4) % 30), c: colour(it.game, h >>> 8) };
      x += sp.w + 1 + (h % 3 === 0 ? 2 : 0);
      return sp;
    });
    return { spines, width: x, off: (r * 377) % x, strip: null };
  });

  function spine(c2d, x, base, w, h, fill, lift) {
    const top = base - h - lift;
    c2d.fillStyle = fill; c2d.fillRect(x, top, w, h);
    c2d.fillStyle = "rgba(255,255,255,0.10)"; c2d.fillRect(x, top, w, 3);
    c2d.fillStyle = "rgba(255,255,255,0.16)"; c2d.fillRect(x + 2, base - h * 0.42 - lift, Math.max(1, w - 4), 7);
    c2d.fillStyle = "rgba(0,0,0,0.25)"; c2d.fillRect(x + w - 1, top, 1, h);
  }

  // Each row of boxes is drawn once into its own canvas; a frame only slides the three strips.
  function renderStrips() {
    for (const row of rows) {
      const s = document.createElement("canvas");
      s.width = Math.ceil(row.width * dpr); s.height = SHELF_H * dpr;
      const c2d = s.getContext("2d");
      c2d.setTransform(dpr, 0, 0, dpr, 0, 0);
      for (const sp of row.spines) spine(c2d, sp.x, SHELF_H, sp.w, sp.h, sp.c, 0);
      row.strip = s;
    }
  }

  const slotX = (k, sw) => 20 + k * sw + (k >= N_TASTE ? GAP : 0);
  // Background, planks, the cart tray and its labels never move, so they are drawn once per resize.
  function renderBack() {
    back = document.createElement("canvas");
    back.width = Math.round(W * dpr); back.height = H * dpr;
    const b = back.getContext("2d");
    b.setTransform(dpr, 0, 0, dpr, 0, 0);
    const bg = b.createLinearGradient(0, 0, 0, H);
    bg.addColorStop(0, "#241e19"); bg.addColorStop(1, "#16120f");
    b.fillStyle = bg; b.fillRect(0, 0, W, H);
    for (let r = 0; r < ROWS; r++) {
      const y = shelfY(r);
      b.fillStyle = "rgba(0,0,0,0.35)"; b.fillRect(0, y - SHELF_H, W, SHELF_H);
      const pl = b.createLinearGradient(0, y, 0, y + PLANK);
      pl.addColorStop(0, "#8a6240"); pl.addColorStop(1, "#4e3523");
      b.fillStyle = pl; b.fillRect(0, y, W, PLANK);
      b.fillStyle = "rgba(0,0,0,0.35)"; b.fillRect(0, y + PLANK, W, 4);
    }
    const sw = (W - 40 - GAP) / N_CART, narrow = W < 560;
    b.fillStyle = "#0f0c0a"; b.fillRect(14, cartY - 50, W - 28, 56);
    b.font = "400 11px 'Geist Mono', monospace"; b.textBaseline = "alphabetic";
    b.fillStyle = "#b9a98f"; b.textAlign = "left";
    b.fillText(narrow ? "STEP 1'S CART" : "STEP 1'S CART · 150 PRODUCTS", 20, cartY - 58);
    b.fillStyle = "#38c2b1"; b.textAlign = "right";
    b.fillText(narrow ? "TEAL = ON THE STAND" : "TEAL: THE 10 THAT GO ON THE STAND", W - 20, cartY - 58);
    b.fillStyle = "#8f806c"; b.textAlign = "center"; b.font = "400 10px 'Geist Mono', monospace";
    b.fillText("100 TASTE MATCHES", slotX(N_TASTE / 2, sw), cartY + 22);
    b.fillText("50 BESTSELLERS", slotX(N_TASTE + (N_CART - N_TASTE) / 2, sw), cartY + 22);
    b.fillStyle = "#3a3029"; b.fillRect(slotX(N_TASTE, sw) - GAP / 2 - 1, cartY - 46, 1, 48);
  }

  function layout() {
    const w = cv.clientWidth;
    if (!w) return;
    const d = Math.min(2, window.devicePixelRatio || 1);
    if (d !== dpr) { dpr = d; renderStrips(); }
    W = w;
    cv.width = Math.round(W * dpr); cv.height = H * dpr;
    renderBack();
  }

  /* ---------- Step 1's cart: 150 boxes fly off the shelves ---------- */
  let selT0 = -1e9, flights = [], hover = null;
  function select(s, idx) {
    const rankOf = new Map(s.recs.map((r, j) => [r.candidate_rank, j]));
    flights = Array.from({ length: N_CART }, (_, k) => {
      const h = hash(k + idx * 7919);
      return {
        k, row: h % ROWS, sx: 20 + (((h >>> 5) % 1000) / 1000) * Math.max(0, W - 40), order: hash(h),
        c: colour(s.candidate_is_game[k] === "1", hash(k * 31 + idx)), rank: rankOf.has(k) ? rankOf.get(k) : -1,
      };
    });
    flights.slice().sort((a, b) => a.order - b.order).forEach((f, n) => { f.delay = LAUNCH + n * 6; });
    selT0 = performance.now();
    kick();
  }

  function drawCart(since) {
    const sw = (W - 40 - GAP) / N_CART, cw = Math.max(1, sw - 1);
    for (const f of flights) {
      const p = reduce.matches ? 1 : clamp01((since - f.delay) / FLY);
      if (p <= 0) continue;
      const e = easeIO(p), sy = shelfY(f.row), ex = slotX(f.k, sw);
      const x = f.sx + (ex - f.sx) * e;
      const base = sy + (cartY - sy) * e - Math.sin(Math.PI * e) * 40;
      const w = 14 + (cw - 14) * e, h = 80 + (44 - 80) * e;
      const glow = f.rank < 0 ? 0 : reduce.matches ? 1 : clamp01((since - GLOW_AT - f.rank * 90) / 400);
      if (glow > 0) {
        // A soft teal halo instead of canvas shadowBlur, which is slow to draw.
        ctx.fillStyle = `rgba(56,194,177,${0.3 * glow})`;
        ctx.fillRect(x - 3, base - h - 4 * glow - 3, w + 6, h + 6);
      }
      spine(ctx, x, base, w, h, glow > 0.4 ? "#38c2b1" : f.c, 4 * glow);
    }
  }

  function draw(now) {
    if (!W || !back) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.drawImage(back, 0, 0, W, H);
    rows.forEach((row, r) => {
      const top = shelfY(r) - SHELF_H;
      for (let x = -row.off; x < W; x += row.width) ctx.drawImage(row.strip, x, top, row.width, SHELF_H);
    });
    if (hover) {
      const sp = rows[hover.r].spines[hover.k], base = shelfY(hover.r);
      // Put the wall back where the box stood, then draw it lifted with a teal outline.
      ctx.drawImage(back, hover.x * dpr, (base - sp.h) * dpr, sp.w * dpr, sp.h * dpr, hover.x, base - sp.h, sp.w, sp.h);
      spine(ctx, hover.x, base, sp.w, sp.h, sp.c, 7);
      ctx.strokeStyle = "#38c2b1"; ctx.lineWidth = 1.5;
      ctx.strokeRect(hover.x - 0.5, base - sp.h - 7.5, sp.w + 1, sp.h + 1);
    }
    drawCart(now - selT0);
  }

  // Ambient drift at 30 frames a second, only while the shelves are on screen and the tab is visible.
  let running = false, visible = true, last = 0, lastDraw = 0;
  const shouldRun = () => visible && !document.hidden && !reduce.matches;
  function frame(now) {
    if (!shouldRun()) { running = false; return; }
    if (now - lastDraw >= FRAME_MS - 2) {
      const dt = last ? Math.min(0.1, (now - last) / 1000) : 0;
      last = now; lastDraw = now;
      rows.forEach((row, r) => {
        if (!hover || hover.r !== r) row.off = (row.off + SPEED[r] * dt) % row.width;
      });
      draw(now);
    }
    requestAnimationFrame(frame);
  }
  function kick() {
    if (shouldRun()) {
      if (!running) { running = true; last = 0; lastDraw = 0; requestAnimationFrame(frame); }
    } else {
      draw(performance.now());
    }
  }
  new IntersectionObserver((es) => { visible = es[0].isIntersecting; kick(); }).observe(cv);
  document.addEventListener("visibilitychange", kick);
  reduce.addEventListener("change", kick);
  new ResizeObserver(() => { layout(); draw(performance.now()); }).observe(cv);
  // The cart labels are drawn with the web font, so redraw them once it arrives.
  if (document.fonts) document.fonts.addEventListener("loadingdone", () => { if (W) { renderBack(); draw(performance.now()); } });

  // Hover (or tap) a box to read its title. The hovered row stops sliding so the box stays under the pointer.
  function probe(ev) {
    const rect = cv.getBoundingClientRect(), mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
    let hit = null;
    for (let r = 0; r < ROWS && !hit; r++) {
      const base = shelfY(r), row = rows[r];
      if (my > base || my < base - SHELF_H) continue;
      for (let k = 0; k < row.spines.length && !hit; k++) {
        const sp = row.spines[k];
        const x0 = (((sp.x - row.off) % row.width) + row.width) % row.width;
        for (const x of [x0 - row.width, x0, x0 + row.width]) {
          if (mx >= x && mx <= x + sp.w && my >= base - sp.h) { hit = { r, k, x }; break; }
        }
      }
    }
    hover = hit;
    if (hit) {
      tip.textContent = rows[hit.r].spines[hit.k].it.title;
      tip.style.left = `${Math.max(4, Math.min(mx + 12, W - 268))}px`;
      tip.style.top = `${Math.max(4, my - 48)}px`;
      tip.classList.add("is-on");
      cv.style.cursor = "pointer";
    } else {
      tip.classList.remove("is-on");
      cv.style.cursor = "default";
    }
    if (!running) draw(performance.now());
  }
  cv.addEventListener("pointermove", probe);
  cv.addEventListener("pointerdown", probe);
  cv.addEventListener("pointerleave", () => { hover = null; tip.classList.remove("is-on"); if (!running) draw(performance.now()); });

  /* ---------- Spotlight dust: CSS-animated, so it costs no script time ---------- */
  const motes = $("rs-motes");
  for (let j = 0; j < 14; j++) {
    const m = el("i");
    const h = hash(j * 13);
    m.style.left = `${30 + (h % 40)}%`;
    m.style.setProperty("--d", `${11 + (h % 9)}s`);
    m.style.setProperty("--w", `${-((h >>> 6) % 14)}s`);
    motes.append(m);
  }

  /* ---------- Receipt and display stand ---------- */
  let standTimer = 0;
  function replay(node, delay) {
    node.classList.remove("is-in");
    if (reduce.matches) { node.classList.add("is-in"); return; }
    void node.offsetWidth;
    if (delay) standTimer = setTimeout(() => node.classList.add("is-in"), delay);
    else node.classList.add("is-in");
  }

  function render() {
    const pool = state.onlyHits ? withHits : shoppers.map((_, i) => i);
    const idx = pool[((state.pos % pool.length) + pool.length) % pool.length];
    const s = shoppers[idx];
    $("rs-which").textContent = state.onlyHits
      ? `Shopper ${idx + 1} of 60 (${pool.indexOf(idx) + 1} of ${pool.length} with a hit)`
      : `Shopper ${idx + 1} of 60, picked at random from the test year`;
    const latest = s.history[s.history.length - 1];
    $("rs-hist-line").textContent =
      `bought ${s.n_history} products before July 2022, most recently “${short(latest.title, 60)}”. Their receipt is below.`;
    $("rs-hist-note").textContent = s.n_history > s.history.length
      ? `Last ${s.history.length} of ${s.n_history}, oldest first`
      : `All ${s.n_history}, oldest first`;

    $("rs-history").replaceChildren(...s.history.map((h, i) => {
      const li = el("li");
      li.style.setProperty("--i", i);
      li.append(el("span", "rs-r-title", short(h.title, 70)), el("span", "rs-r-store", h.store || ""));
      li.title = h.title;
      return li;
    }));
    replay($("rs-receipt"), 0);

    const k = s.recs.filter((r) => r.from_popularity).length;
    $("rs-src-line").textContent = k === 0 ? "All 10 came from the taste matches."
      : k === 10 ? "All 10 came from the bestsellers."
      : `${k} of the 10 came from the bestseller half of the cart, ${10 - k} from the taste matches.`;

    $("rs-stand").replaceChildren(...s.recs.map((r, i) => {
      const li = el("li");
      li.style.setProperty("--i", i);
      const box = el("div", "rs-box");
      box.append(el("div", "rs-num", String(i + 1).padStart(2, "0")), el("div", "rs-box-title", r.title));
      box.append(el("div", "rs-box-store", r.store || ""));
      if (r.new) box.append(el("span", "rs-new", "New release"));
      box.append(el("div", "rs-box-src", r.from_popularity ? "In the cart as a bestseller"
        : `Taste match no. ${r.candidate_rank + 1} of 100`));
      if (r.bought) box.append(el("div", "rs-sticker", "They bought it"));
      box.title = r.title;
      const talk = el("div", "rs-talker");
      talk.append(el("b", null, "Why it's here"), document.createTextNode(r.reasons.join(" · ") || "Overall score"));
      li.append(box, talk);
      return li;
    }));
    clearTimeout(standTimer);
    replay($("rs-stand"), STAND_AT);
    select(s, idx);
  }

  $("rs-next").addEventListener("click", () => { state.pos += 1; render(); });
  $("rs-prev").addEventListener("click", () => { state.pos -= 1; render(); });
  $("rs-hits").addEventListener("change", (e) => { state.onlyHits = e.target.checked; state.pos = 0; render(); });

  layout();
  render();
}
