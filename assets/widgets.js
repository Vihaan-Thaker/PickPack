/* PickPack blog widgets. Plain JS, no build step.
   Each widget mounts into <div class="widget" data-widget="NAME">:
   grow (what grows past the window; paper Table 8 prefill times), pack (position maps), pick (the skip test), probe (what Pick skips; assets/data/probe_qwen3_8b.json),
   anypack (Pack alone vs Pick on top), dial (sparsity sweep), released (released recipes, 1M-4M).
   Sources: arXiv paper tables, wt-jet-blasst/accuracy_stats.json + QWEN3_SPARSITY_SWEEP_STATUS.md (sweep),
   the rebuttal results doc (LogN Table 1, local window, 4M Pack-only), wt-sparsity-probe (probe).
   DCA settings match our runs (context_extn/dca.py: max distance 24,576, local window 4,096). */
(function () {
  'use strict';
  const SVGNS = 'http://www.w3.org/2000/svg';
  const redrawers = [];

  // ---------- small helpers ----------
  function h(tag, attrs, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === 'class') e.className = v;
      else if (k === 'style') e.style.cssText = v;
      else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
      else e.setAttribute(k, v);
    }
    for (const c of kids.flat()) if (c !== null && c !== undefined) e.append(c.nodeType ? c : document.createTextNode(String(c)));
    return e;
  }
  function s(tag, attrs, text) {
    const e = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs || {})) if (v !== null && v !== undefined) e.setAttribute(k, v);
    if (text !== undefined) e.textContent = text;
    return e;
  }
  const cssv = (node, name) => getComputedStyle(node).getPropertyValue(name).trim();
  const tok = n => n >= 1048576 ? (n / 1048576) + 'M' : n >= 1024 ? Math.round(n / 1024) + 'K' : String(n);
  const num = n => Math.round(n).toLocaleString('en-US');
  const pct = (x, d = 0) => (100 * x).toFixed(d) + '%';

  function hexRgb(hex) { const v = parseInt(hex.replace('#', ''), 16); return [(v >> 16) & 255, (v >> 8) & 255, v & 255]; }
  function ramp(root) {
    const stops = ['--seq0', '--seq1', '--seq2', '--seq3', '--seq4'].map(n => hexRgb(cssv(root, n)));
    const cache = [];
    for (let i = 0; i <= 100; i++) {
      const t = i / 100 * (stops.length - 1), k = Math.min(stops.length - 2, Math.floor(t)), f = t - k;
      const c = stops[k].map((a, m) => Math.round(a + (stops[k + 1][m] - a) * f));
      cache.push(`rgb(${c[0]},${c[1]},${c[2]})`);
    }
    return x => cache[Math.max(0, Math.min(100, Math.round(x * 100)))];
  }
  function gradientCss(root) {
    return 'linear-gradient(90deg,' + ['--seq0', '--seq1', '--seq2', '--seq3', '--seq4'].map(n => cssv(root, n)).join(',') + ')';
  }
  function makeCanvas(w, hgt) {
    const c = h('canvas');
    const dpr = window.devicePixelRatio || 1;
    c.width = Math.round(w * dpr); c.height = Math.round(hgt * dpr);
    c.style.width = w + 'px';
    const ctx = c.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return [c, ctx];
  }
  // Pointer position in the element's own CSS-pixel frame (handles CSS down-scaling).
  function localXY(ev, el, w, hgt) {
    const r = el.getBoundingClientRect();
    return [(ev.clientX - r.left) * w / r.width, (ev.clientY - r.top) * hgt / r.height];
  }
  function seg(label, options, value, onChange) {
    const wrap = h('div', { class: 'seg', role: 'radiogroup', 'aria-label': label });
    const btns = options.map(o => {
      const b = h('button', { type: 'button', role: 'radio' }, o.label);
      b.addEventListener('click', () => { set(o.value); onChange(o.value); });
      wrap.append(b);
      return [o.value, b];
    });
    function set(v) { for (const [val, b] of btns) { b.classList.toggle('on', val === v); b.setAttribute('aria-checked', String(val === v)); } }
    set(value);
    wrap.set = set;
    return wrap;
  }
  function tooltip(root) {
    const t = h('div', { class: 'tip', role: 'status' });
    root.append(t);
    return {
      show(ev, lines) {
        t.replaceChildren(...lines.map((l, i) => h('div', { class: i === 0 ? 'tip-strong' : null }, l)));
        t.style.display = 'block';
        const r = root.getBoundingClientRect();
        let x = ev.clientX - r.left + 14, y = ev.clientY - r.top + 14;
        if (x + t.offsetWidth > r.width - 4) x = ev.clientX - r.left - t.offsetWidth - 14;
        if (y + t.offsetHeight > r.height - 4) y = ev.clientY - r.top - t.offsetHeight - 14;
        t.style.left = Math.max(4, x) + 'px'; t.style.top = Math.max(4, y) + 'px';
      },
      hide() { t.style.display = 'none'; }
    };
  }
  function dataTable(caption, head, rows) {
    return h('details', { class: 'data' }, h('summary', {}, caption),
      h('table', {}, h('thead', {}, h('tr', {}, head.map(x => h('th', {}, x)))),
        h('tbody', {}, rows.map(r => h('tr', {}, r.map(x => h('td', {}, x)))))));
  }
  function mulberry32(a) {
    return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  }

  // =====================================================================
  // 0. GROW: what grows when the context grows past the trained window
  // =====================================================================
  // Prefill times: paper Table 8, dense attention under the Jet-Long map, Qwen3-8B, H200 (two GPUs at 1M).
  const PREFILL = [[131072, 15.2], [262144, 54.4], [524288, 197.1], [1048576, 759.9]];
  function growWidget(root) {
    const W = 32768, T0 = 15, T1 = 22;                       // log2 range: 32K .. 4M
    let t = 17;                                              // log2 of the context length
    const tip = tooltip(root);
    const svg = s('svg', { class: 'chart', viewBox: '0 0 720 270', width: 720, role: 'img', 'aria-label': 'Three effects of a longer context' });
    svg.style.touchAction = 'none';
    svg.style.userSelect = 'none'; svg.style.webkitUserSelect = 'none';
    const slider = h('input', { type: 'range', min: T0, max: T1, step: 0.01, value: t, 'aria-label': 'Context length', style: 'width:260px' });
    const lenOut = h('span', { style: 'font-variant-numeric:tabular-nums;color:var(--ink-2)' });
    slider.addEventListener('input', () => { t = +slider.value; draw(); });
    root.append(
      h('p', { class: 'w-title' }, 'What grows when a model trained on 32K reads more'),
      h('p', { class: 'w-sub' }, 'Drag the slider, or drag along any panel. Left: query–key pairs farther apart than any seen in training. Middle: an idealized case, one relevant key that takes half the attention at 32K while every other key scores the same; its share falls as keys are added. Right: measured dense prefill time for Qwen3-8B (H200, two GPUs at 1M).'),
      h('div', { class: 'w-controls' }, h('span', {}, h('span', { class: 'w-label' }, 'Context'), slider), lenOut),
      svg);

    const unseen = l => l <= W ? 0 : (l - W) * (l - W + 1) / (l * (l + 1));
    const share = l => (W - 1) / (W - 1 + l - 1);
    const fmtLen = l => l >= 1048576 ? (+(l / 1048576).toFixed(l < 10485760 ? 1 : 0)) + 'M' : Math.round(l / 1024) + 'K';
    const PW = 204, GAP = 40, TOP = 78, BOTTOM = 222;
    const px = p => p * (PW + GAP) + 8;
    const xOf = (p, tt) => px(p) + PW * (tt - T0) / (T1 - T0);
    const yv = v => BOTTOM - (BOTTOM - TOP) * v;

    // dragging anywhere inside a panel moves the context length
    let dragging = false;
    const setFromPointer = ev => {
      const r = svg.getBoundingClientRect(), x = (ev.clientX - r.left) * 720 / r.width;
      const p = Math.max(0, Math.min(2, Math.floor((x - 8 + GAP / 2) / (PW + GAP))));
      t = Math.max(T0, Math.min(T1, T0 + (T1 - T0) * (x - px(p)) / PW));
      const snap = Math.round(t);                            // snap to powers of two when close
      if (Math.abs(t - snap) < 0.06) t = snap;
      slider.value = t; draw();
    };
    svg.addEventListener('pointerdown', ev => { ev.preventDefault(); window.getSelection().removeAllRanges(); dragging = true; svg.setPointerCapture(ev.pointerId); tip.hide(); setFromPointer(ev); });
    svg.addEventListener('pointermove', ev => { if (dragging) setFromPointer(ev); });
    const end = ev => { dragging = false; if (svg.hasPointerCapture(ev.pointerId)) svg.releasePointerCapture(ev.pointerId); };
    svg.addEventListener('pointerup', end); svg.addEventListener('pointercancel', end);
    svg.addEventListener('mousedown', ev => ev.preventDefault());
    svg.addEventListener('selectstart', ev => ev.preventDefault());
    svg.style.cursor = 'ew-resize';

    function draw() {
      const c = k => cssv(root, k), L = 2 ** t;
      lenOut.textContent = `${num(L)} tokens · ${+(L / W).toFixed(L / W < 10 ? 1 : 0)}× the trained window`;
      svg.replaceChildren();
      // prefill readout: a measured value, or the two measurements around L
      const exact = PREFILL.find(([l]) => Math.abs(Math.log2(l) - t) < 0.02);
      const lo = [...PREFILL].reverse().find(([l]) => l <= L), hi = PREFILL.find(([l]) => l >= L);
      const prefillText = exact ? exact[1].toFixed(1) + ' s'
        : lo && hi ? `between ${Math.round(lo[1])} and ${Math.round(hi[1])} s` : 'not measured';
      const titles = ['Pairs at unseen distances', 'Attention on the one relevant key', 'Dense prefill time per request'];
      const values = [pct(unseen(L)), share(L) < 0.1 ? pct(share(L), 1) : pct(share(L)), prefillText];
      titles.forEach((title, p) => {
        svg.append(s('text', { x: px(p), y: 14, 'font-size': 12, fill: c('--ink-2') }, title));
        const small = p === 2 && !exact;
        svg.append(s('text', { x: px(p), y: 46, 'font-size': small ? 15 : 26, 'font-weight': 600, fill: c('--ink') }, values[p]));
      });
      // panels A and B: curves over log2(L)
      [[unseen, 0], [share, 1]].forEach(([f, p]) => {
        for (const v of [0, 0.5, 1]) {
          svg.append(s('line', { x1: px(p), x2: px(p) + PW, y1: yv(v), y2: yv(v), stroke: v === 0 ? c('--axis') : c('--rule') }));
          svg.append(s('text', { x: px(p) + PW + 4, y: yv(v) + 4, 'font-size': 10, fill: c('--ink-3') }, pct(v)));
        }
        let d = '';
        for (let tt = T0; tt <= T1 + 1e-9; tt += 0.05) d += (d ? 'L' : 'M') + xOf(p, tt).toFixed(1) + ',' + yv(f(2 ** tt)).toFixed(1);
        svg.append(s('path', { d, fill: 'none', stroke: c('--s1'), 'stroke-width': 2, 'stroke-linejoin': 'round' }));
      });
      // panel C: measured prefill bars on the same log axis
      const ymax = 800, by = v => BOTTOM - (BOTTOM - TOP) * v / ymax, bw = 20;
      svg.append(s('line', { x1: px(2), x2: px(2) + PW, y1: BOTTOM, y2: BOTTOM, stroke: c('--axis') }));
      PREFILL.forEach(([l, sec], i) => {
        const xc = xOf(2, Math.log2(l)), x0 = xc - bw / 2, y1 = by(sec), r = Math.min(4, (BOTTOM - y1) / 2);
        const near = exact ? exact[0] === l : (lo && lo[0] === l) || (hi && hi[0] === l);
        const bar = s('path', { d: `M${x0},${BOTTOM}V${y1 + r}Q${x0},${y1} ${x0 + r},${y1}H${x0 + bw - r}Q${x0 + bw},${y1} ${x0 + bw},${y1 + r}V${BOTTOM}Z`, fill: c('--s1'), opacity: near ? 1 : 0.35 });
        bar.addEventListener('pointermove', ev => { if (!dragging) tip.show(ev, [`${sec.toFixed(1)} s`, `${tok(l)} tokens, dense prefill`, i ? `${(sec / PREFILL[i - 1][1]).toFixed(1)}× the time for 2× the tokens` : 'Qwen3-8B, H200']); });
        bar.addEventListener('pointerleave', () => tip.hide());
        svg.append(bar);
        svg.append(s('text', { x: xc, y: y1 - 5, 'text-anchor': 'middle', 'font-size': 10.5, fill: c('--ink-2') }, Math.round(sec)));
      });
      // shared x labels and the moving marker in all three panels
      [0, 1, 2].forEach(p => {
        for (const l of [32768, 262144, 4194304]) svg.append(s('text', { x: xOf(p, Math.log2(l)), y: BOTTOM + 16, 'text-anchor': 'middle', 'font-size': 10, fill: c('--ink-3') }, tok(l)));
        svg.append(s('line', { x1: xOf(p, t), x2: xOf(p, t), y1: TOP - 6, y2: BOTTOM, stroke: c('--ink-3'), 'stroke-width': 1, 'stroke-dasharray': '3 3' }));
      });
      svg.append(s('circle', { cx: xOf(0, t), cy: yv(unseen(L)), r: 6, fill: c('--s1'), stroke: c('--surface'), 'stroke-width': 2 }));
      svg.append(s('circle', { cx: xOf(1, t), cy: yv(share(L)), r: 6, fill: c('--s1'), stroke: c('--surface'), 'stroke-width': 2 }));
      svg.append(s('text', { x: px(0), y: 262, 'font-size': 10.5, fill: c('--ink-3') }, 'context length (log scale) →'));
      svg.append(s('text', { x: px(1), y: 262, 'font-size': 10.5, fill: c('--ink-3') }, 'context length (log scale) →'));
      svg.append(s('text', { x: px(2), y: 262, 'font-size': 10.5, fill: c('--ink-3') }, 'seconds; measured at 128K–1M only'));
    }
    draw();
    return draw;
  }

  // =====================================================================
  // 1. PACK: several position maps, the distances they produce, and a
  //    token-level zoom showing where consecutive keys are placed.
  // =====================================================================
  function packWidget(root) {
    const W = 32768;
    const JL_LOCAL = 2048;                                   // Jet-Long local window
    const DCA_MAX = 24576, DCA_LOCAL = 4096, DCA_S = DCA_MAX - DCA_LOCAL;   // our DCA setting
    const N = 200, SIZE = 340, PAD = 22, NK = 16;
    let L = 131072, map = 'jetlong', focus = null;
    const G = () => Math.max(1, Math.ceil(L / W));
    const MAPS = {
      native: {
        label: 'Native',
        phi: (i, j) => [i, j],
        desc: () => 'No map: every pair keeps its true distance. Past 32K, attention sees distances it never saw in training.'
      },
      pi: {
        label: 'PI',
        phi: (i, j) => { const r = Math.min(1, W / L); return [i * r, j * r]; },
        desc: () => L <= W ? 'Position Interpolation: the context fits, so nothing changes.'
          : `Position Interpolation divides every position by ${L / W}. Distances stay in range, but neighbouring tokens end up ${(W / L).toFixed(L / W > 8 ? 3 : 2)} apart, at fractional positions the model never saw.`
      },
      jetlong: {
        label: 'Jet-Long',
        phi: (i, j) => (i - j < JL_LOCAL ? [i, j] : [Math.floor(i / G()), Math.floor(j / G())]),
        desc: () => L <= W ? 'Jet-Long: the context fits, so nothing changes.'
          : `Jet-Long (like Self-Extend) keeps keys within ${tok(JL_LOCAL)} of the query at their true positions and divides the rest by G = ${G()}, rounding down, so every ${G()} consecutive tokens share one position.`
      },
      dca: {
        label: 'DCA',
        phi: (i, j) => {
          const ci = Math.floor(i / DCA_S), cj = Math.floor(j / DCA_S), pk = j % DCA_S;
          if (ci === cj) return [i % DCA_S, pk];
          if (ci - cj === 1) return [Math.min(i % DCA_S + DCA_S, DCA_MAX), pk];
          return [DCA_MAX, pk];
        },
        desc: () => `Dual Chunk Attention cuts the sequence into chunks of ${num(DCA_S)} tokens. A key keeps its position inside its chunk, so neighbours stay one apart, but the same positions repeat in every chunk.`
      }
    };
    const phi = (i, j) => MAPS[map].phi(i, j);
    const dist = (i, j) => { const p = phi(i, j); return p[0] - p[1]; };

    const tip = tooltip(root);
    const [cv, ctx] = makeCanvas(SIZE + PAD, SIZE + PAD);
    const zoom = s('svg', { class: 'chart', viewBox: '0 0 720 178', width: 720, role: 'img' });
    const zoomHead = h('div', { class: 'w-label', style: 'margin:14px 0 2px' });
    const zoomFoot = h('div', { class: 'w-note', style: 'margin-top:2px' });
    const desc = h('p', { class: 'w-sub', style: 'min-height:38px;margin:0 0 10px' });
    const bigV = h('div', { class: 'v' }), bigL = h('div', { class: 'l' });
    const keysV = h('div', { class: 'v' }), keysL = h('div', { class: 'l' });
    const grad = h('span', { class: 'gradbar' });

    root.append(
      h('p', { class: 'w-title' }, 'Where each position map puts the keys'),
      h('p', { class: 'w-sub' }, 'A model trained on a 32K window. Left: the distance attention sees for every query–key pair (upper triangle masked). Hover over it to zoom in on 16 consecutive keys.'),
      h('div', { class: 'w-controls' },
        h('span', {}, h('span', { class: 'w-label' }, 'Context'),
          seg('Context length', [32768, 65536, 131072, 262144, 524288, 1048576].map(v => ({ value: v, label: tok(v) })), L, v => { L = v; focus = null; draw(); })),
        h('span', {}, h('span', { class: 'w-label' }, 'Map'),
          seg('Position map', Object.entries(MAPS).map(([k, m]) => ({ value: k, label: m.label })), map, v => { map = v; draw(); }))),
      desc,
      h('div', { class: 'w-row' },
        h('div', {}, cv),
        h('div', { class: 'w-col' },
          h('div', { class: 'stat' }, bigV, bigL),
          h('div', { class: 'stat' }, keysV, keysL),
          h('div', { class: 'legend', style: 'flex-direction:column;gap:6px' },
            h('span', {}, h('span', { style: 'white-space:nowrap' }, '0', grad, tok(W)), h('br'), 'distance seen in training'),
            h('span', {}, h('span', { class: 'sw sq', style: 'background:var(--ood)' }), 'beyond ' + tok(W) + ': never seen in training')))),
      zoomHead, zoom, zoomFoot);

    function drawMatrix() {
      const col = ramp(root), ood = cssv(root, '--ood'), ink3 = cssv(root, '--ink-3');
      grad.style.background = gradientCss(root);
      ctx.clearRect(0, 0, SIZE + PAD, SIZE + PAD);
      const c = SIZE / N;
      for (let a = 0; a < N; a++) {
        const i = Math.floor((a + 0.5) * L / N);
        for (let b = 0; b <= a; b++) {
          const d = dist(i, Math.floor((b + 0.5) * L / N));
          ctx.fillStyle = d >= W ? ood : col(d / W);
          ctx.fillRect(PAD + b * c, PAD + a * c, c + 0.6, c + 0.6);
        }
      }
      ctx.fillStyle = ink3; ctx.font = '11px system-ui, sans-serif'; ctx.textBaseline = 'middle';
      ctx.textAlign = 'left'; ctx.fillText('key position j →', PAD, 9);
      ctx.textAlign = 'right'; ctx.fillText(tok(L), PAD + SIZE, 9);
      ctx.save(); ctx.translate(9, PAD); ctx.rotate(Math.PI / 2); ctx.textAlign = 'left'; ctx.fillText('query position i →', 0, 0); ctx.restore();
      if (focus) {
        ctx.strokeStyle = cssv(root, '--ink'); ctx.lineWidth = 1.5;
        ctx.strokeRect(PAD + focus.b * c - 2, PAD + focus.a * c - 2, c + 4, c + 4);
      }
    }

    function zoomKeys() {
      let i = L - 1, j0 = Math.floor(L / 4 / 64) * 64;
      if (focus) { i = focus.i; j0 = Math.max(0, Math.min(i - NK + 1, Math.floor(focus.j / 16) * 16)); }
      if (map === 'dca' && Math.floor(j0 / DCA_S) !== Math.floor((j0 + NK - 1) / DCA_S)) j0 = Math.floor((j0 + NK - 1) / DCA_S) * DCA_S;
      j0 = Math.max(0, Math.min(j0, i - NK + 1));
      return { i, j0 };
    }
    const fmtPos = v => Number.isInteger(v) ? num(v) : v.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 3 });

    function drawZoom() {
      const { i, j0 } = zoomKeys();
      const col = ramp(root), ood = cssv(root, '--ood'), c = k => cssv(root, k);
      const keys = Array.from({ length: NK }, (_, k) => j0 + k);
      const P = keys.map(j => phi(i, j));
      const mk = P.map(p => p[1]), dk = P.map(p => p[0] - p[1]);
      const XL = 150, XR = 700, dx = (XR - XL) / (NK - 1), YT = 44, YB = 128;
      const xt = k => XL + k * dx;
      const lo = Math.min(...mk), hi = Math.max(...mk), mid = (lo + hi) / 2, xc = XL + (NK - 1) * dx / 2;
      const xb = m => xc + (m - mid) * dx;
      zoom.replaceChildren();
      zoom.setAttribute('aria-label', `Positions of keys ${j0} to ${j0 + NK - 1} under the ${MAPS[map].label} map`);
      // row labels
      zoom.append(s('text', { x: 0, y: YT + 4, 'font-size': 11, fill: c('--ink-3') }, 'tokens j (consecutive)'));
      zoom.append(s('text', { x: 0, y: YB + 4, 'font-size': 11, fill: c('--ink-3') }, 'position the key gets'));
      // bottom axis with integer ticks (same scale as the top row: one position = one token spacing)
      zoom.append(s('line', { x1: XL - 20, x2: XR + 10, y1: YB, y2: YB, stroke: c('--axis') }));
      for (let t = Math.floor(lo) - 1; t <= Math.ceil(hi) + 1; t++) {
        const x = xb(t); if (x < XL - 20 || x > XR + 10) continue;
        zoom.append(s('line', { x1: x, x2: x, y1: YB - 4, y2: YB + 4, stroke: c('--axis') }));
      }
      // connectors and dots
      const groups = new Map();
      keys.forEach((j, k) => {
        const color = dk[k] >= W ? ood : col(dk[k] / W);
        zoom.append(s('line', { x1: xt(k), y1: YT + 6, x2: xb(mk[k]), y2: YB - 6, stroke: color, 'stroke-width': 1.5 }));
        zoom.append(s('circle', { cx: xt(k), cy: YT, r: 4.5, fill: c('--ink-2') }));
        const key = mk[k].toFixed(4);
        if (!groups.has(key)) groups.set(key, { m: mk[k], n: 0, color, d: dk[k], ks: [] });
        const g = groups.get(key); g.n++; g.ks.push(j);
      });
      const gl = [...groups.values()];
      gl.forEach(g => {
        const dot = s('circle', { cx: xb(g.m), cy: YB, r: 5.5, fill: g.color, stroke: c('--surface'), 'stroke-width': 2 });
        const hit = s('circle', { cx: xb(g.m), cy: YB, r: 11, fill: 'transparent' });
        hit.addEventListener('pointermove', ev => tip.show(ev, [
          `position ${fmtPos(g.m)}`,
          g.n > 1 ? `${g.n} keys share it: ${num(g.ks[0])}–${num(g.ks[g.ks.length - 1])}` : `key ${num(g.ks[0])}`,
          `distance to the query: ${fmtPos(g.d)}${g.d >= W ? ' (never seen in training)' : ''}`]));
        hit.addEventListener('pointerleave', () => tip.hide());
        zoom.append(dot, hit);
        if (g.n > 1) zoom.append(s('text', { x: xb(g.m), y: YB - 12, 'text-anchor': 'middle', 'font-size': 11, 'font-weight': 600, fill: c('--ink') }, '×' + g.n));
      });
      // labels: first/last token; first/last distinct position
      const lab = (x, y, text, anchor) => zoom.append(s('text', { x, y, 'text-anchor': anchor, 'font-size': 11, fill: c('--ink-2') }, text));
      lab(xt(0), YT - 12, num(keys[0]), 'middle'); lab(xt(NK - 1), YT - 12, num(keys[NK - 1]), 'middle');
      const first = gl[0], last = gl[gl.length - 1];
      lab(xb(first.m), YB + 22, fmtPos(first.m), gl.length > 1 && xb(last.m) - xb(first.m) < 90 ? 'end' : 'middle');
      if (gl.length > 1) lab(xb(last.m), YB + 22, fmtPos(last.m), xb(last.m) - xb(first.m) < 90 ? 'start' : 'middle');
      if (map === 'pi' && L > W) lab(xc, YB + 40, 'ticks are whole positions; PI puts keys between them', 'middle');
      const q = phi(i, keys[0])[0];
      zoomHead.textContent = `Zoom: query ${num(i)} and keys ${num(keys[0])}–${num(keys[NK - 1])}` + (focus ? '' : ' (hover over the matrix to move)');
      const merged = gl.length < NK;
      zoomFoot.textContent = `The query is placed at position ${fmtPos(q)}. ` + (dk[0] >= W
        ? `These keys are ${num(i - keys[0])} tokens back, outside anything seen in training.`
        : merged ? `${NK} consecutive keys share ${gl.length} position${gl.length > 1 ? 's' : ''}; the distance to the first is ${fmtPos(dk[0])}.`
          : `Each key keeps its own position; the distance to the first is ${fmtPos(dk[0])}.`);
    }

    function drawStats() {
      desc.textContent = MAPS[map].desc();
      const total = L * (L + 1) / 2, far = L > W ? (L - W) * (L - W + 1) / 2 : 0;
      const frac = map === 'native' ? far / total : 0;
      bigV.textContent = pct(frac);
      bigL.textContent = frac > 0 ? 'of query–key pairs are farther apart than any pair the model saw in training.'
        : map === 'native' ? 'of pairs are out of range: the context fits in the trained window.'
          : 'of pairs are out of range: the map places every pair inside the trained window.';
      keysV.textContent = num(L);
      keysL.textContent = L > W
        ? `keys compete in the softmax of the last query, ${L / W}× more than in training, whatever the map.`
        : 'keys compete in the softmax of the last query, the most it saw in training.';
    }
    function draw() { drawStats(); drawMatrix(); drawZoom(); }

    cv.addEventListener('pointermove', ev => {
      const [x, y] = localXY(ev, cv, SIZE + PAD, SIZE + PAD);
      const a = Math.floor((y - PAD) / (SIZE / N)), b = Math.floor((x - PAD) / (SIZE / N));
      if (a < 0 || b < 0 || a >= N || b >= N || b > a) { tip.hide(); return; }
      const i = Math.floor((a + 0.5) * L / N), j = Math.floor((b + 0.5) * L / N);
      if (!focus || focus.a !== a || focus.b !== b) { focus = { a, b, i, j }; drawMatrix(); drawZoom(); }
      const d = dist(i, j);
      tip.show(ev, [`query ${num(i)} · key ${num(j)}`, `true distance ${num(i - j)} → ${fmtPos(d)}${d >= W ? ' (never seen)' : ''}`]);
    });
    cv.addEventListener('pointerleave', () => { tip.hide(); });
    draw();
    return draw;
  }

  // =====================================================================
  // 2. PICK: the skip test, one far tile at a time (synthetic scores)
  // =====================================================================
  function pickWidget(root) {
    const NF = 40, T = 32, NL = 4, D = 16;
    const VW = 720, VH = 300, M = { l: 44, r: 12, t: 14, b: 46 };
    let seed = 11, logLam = Math.log(1e-3), cursor = NF, timer = null, data = null, lastMsg = '', target = 0.5;
    const tip = tooltip(root);
    const svg = s('svg', { class: 'chart', viewBox: `0 0 ${VW} ${VH}`, width: VW, role: 'img', 'aria-label': 'Tile maxima, running maximum and skip threshold for one query row' });
    const status = h('div', { class: 'w-status', 'aria-live': 'polite' });
    const kv = h('div', { class: 'kv' });
    const slider = h('input', { type: 'range', min: 0, max: 1000, step: 1, 'aria-label': 'Threshold lambda' });
    const lamOut = h('span', { style: 'font-variant-numeric:tabular-nums;min-width:150px;display:inline-block' });
    const LMIN = Math.log(1e-6), LMAX = Math.log(0.5);
    const toSlider = v => Math.round((v - LMIN) / (LMAX - LMIN) * 1000);
    slider.addEventListener('input', () => { logLam = LMIN + (LMAX - LMIN) * slider.value / 1000; cursor = NF; stop(); targetSeg.set(null); draw(); });
    const targetSeg = seg('Calibrate to a target sparsity', [0.2, 0.4, 0.5, 0.6, 0.8].map(v => ({ value: v, label: pct(v) })), target, v => { target = v; stop(); calibrate(v); cursor = NF; draw(); });

    const playBtn = h('button', { class: 'btn', type: 'button' }, 'Play');
    function stop() { if (timer) { clearInterval(timer); timer = null; } playBtn.textContent = 'Play'; }
    function step() { if (cursor >= NF) cursor = 0; else cursor++; draw(); if (cursor >= NF) stop(); }
    playBtn.addEventListener('click', () => {
      if (timer) { stop(); return; }
      if (cursor >= NF) { cursor = 0; draw(); }
      playBtn.textContent = 'Pause';
      timer = setInterval(step, 260);
    });

    root.append(
      h('p', { class: 'w-title' }, 'A Pick rule inside the tile loop (BLASST’s test), one query row at a time'),
      h('p', { class: 'w-sub' }, 'Synthetic scores for illustration: an attention sink, three tiles with real evidence, a few distractors, and background keys. Each bar is a tile’s largest score.'),
      h('div', { class: 'w-controls' },
        h('button', { class: 'btn', type: 'button', onclick: () => { stop(); step(); } }, 'Step'),
        playBtn,
        h('button', { class: 'btn', type: 'button', onclick: () => { stop(); cursor = 0; draw(); } }, 'Reset'),
        h('span', {}, h('span', { class: 'w-label' }, 'threshold λ'), slider, ' ', lamOut),
        h('span', {}, h('span', { class: 'w-label' }, 'calibrate λ to skip'), targetSeg),
        h('button', { class: 'btn', type: 'button', onclick: () => { stop(); seed++; gen(); calibrate(target); targetSeg.set(target); cursor = NF; draw(); } }, 'New sample')),
      h('div', { class: 'legend' },
        h('span', {}, h('span', { class: 'sw sq', style: 'background:var(--s1)' }), 'far tile, computed'),
        h('span', {}, h('span', { class: 'sw sq', style: 'background:var(--skip)' }), 'far tile, skipped'),
        h('span', {}, h('span', { class: 'sw sq', style: 'background:var(--s3)' }), 'local window (always dense)'),
        h('span', {}, h('span', { class: 'line' }), 'running max u'),
        h('span', {}, h('span', { class: 'dash' }), 'threshold u + log λ')),
      svg, status,
      h('div', { class: 'w-row', style: 'margin-top:8px' }, h('div', { class: 'w-col' }, kv)),
      h('p', { class: 'w-note' }, 'One row is shown. The kernel tests a block of query rows together and keeps a tile if any row passes. Skipping a tile saves its exponentials and its product with V; its scores QKᵀ are still computed for the test.'));

    function gen() {
      const rnd = mulberry32(seed * 9973 + 1);
      const gauss = () => { let u = 0; while (u === 0) u = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rnd()); };
      const far = Array.from({ length: NF }, () => Array.from({ length: T }, () => 1.1 * gauss() - 1.6));
      far[0][0] = 8 + rnd();                                   // attention sink
      const pool = Array.from({ length: NF - 3 }, (_, k) => k + 3).sort(() => rnd() - 0.5);
      const ev = pool.slice(0, 3), dis = pool.slice(3, 8);
      for (const t of ev) far[t][Math.floor(rnd() * T)] = 5.6 + 1.8 * rnd();
      for (const t of dis) far[t][Math.floor(rnd() * T)] = 2.2 + 1.6 * rnd();
      const local = Array.from({ length: NL }, (_, t) => Array.from({ length: T }, (_, k) => 1.0 * gauss() + 0.4 + 1.2 * (t * T + k) / (NL * T)));
      const V = Array.from({ length: (NF + NL) * T }, () => Array.from({ length: D }, gauss));
      data = { far, local, V, ev: new Set(ev), dis: new Set(dis), tmax: far.map(r => Math.max(...r)) };
    }
    // Run the online rule over all far tiles with threshold log(lambda) = ll.
    function run(ll) {
      let u = -Infinity;
      const keep = [], ubefore = [];
      for (let c = 0; c < NF; c++) {
        ubefore.push(u);
        const k = u === -Infinity || data.tmax[c] - u >= ll;
        keep.push(k);
        if (k) u = Math.max(u, data.tmax[c]);
      }
      return { keep, ubefore };
    }
    function calibrate(target) {
      let lo = LMIN, hi = LMAX;
      for (let it = 0; it < 60; it++) {
        const mid = (lo + hi) / 2;
        const sk = run(mid).keep.filter(k => !k).length / NF;
        if (sk < target) lo = mid; else hi = mid;
      }
      logLam = hi; slider.value = toSlider(logLam);
    }
    function metrics(keep) {
      const z = [], w = [];
      data.far.forEach((row, c) => row.forEach(x => { z.push(x); w.push(keep[c]); }));
      data.local.forEach(row => row.forEach(x => { z.push(x); w.push(true); }));
      const zm = Math.max(...z);
      const e = z.map(x => Math.exp(x - zm));
      const Z = e.reduce((a, b) => a + b, 0), Zk = e.reduce((a, b, k) => a + (w[k] ? b : 0), 0);
      const o = new Array(D).fill(0), os = new Array(D).fill(0);
      e.forEach((x, k) => { for (let d = 0; d < D; d++) { o[d] += x / Z * data.V[k][d]; if (w[k]) os[d] += x / Zk * data.V[k][d]; } });
      const nrm = v => Math.sqrt(v.reduce((a, b) => a + b * b, 0));
      return { dropped: 1 - Zk / Z, err: nrm(o.map((x, d) => x - os[d])) / nrm(o) };
    }

    function draw() {
      const { keep, ubefore } = run(logLam);
      lamOut.textContent = `= ${Math.exp(logLam).toExponential(1)}  (log λ = ${logLam.toFixed(1)})`;
      const cols = { s1: cssv(root, '--s1'), s3: cssv(root, '--s3'), skip: cssv(root, '--skip'), ink: cssv(root, '--ink'), ink3: cssv(root, '--ink-3'), rule: cssv(root, '--rule'), axis: cssv(root, '--axis'), panel: cssv(root, '--panel') };
      svg.replaceChildren();
      const all = data.tmax.concat(data.local.map(r => Math.max(...r)));
      const lo = Math.floor(Math.min(...all) - 1), hi = Math.ceil(Math.max(...all) + 0.5);
      const PW = VW - M.l - M.r, PH = VH - M.t - M.b;
      const slots = NF + 1.5 + NL, band = PW / slots, bw = Math.min(14, band * 0.66);
      const xc = k => M.l + band * (k < NF ? k + 0.5 : k + 2);
      const y = v => M.t + PH * (hi - v) / (hi - lo);
      // grid + y ticks
      for (let v = Math.ceil(lo / 2) * 2; v <= hi; v += 2) {
        svg.append(s('line', { x1: M.l, x2: VW - M.r, y1: y(v), y2: y(v), stroke: cols.rule, 'stroke-width': 1 }));
        svg.append(s('text', { x: M.l - 6, y: y(v) + 4, 'text-anchor': 'end', 'font-size': 11, fill: cols.ink3 }, v));
      }
      svg.append(s('text', { x: 12, y: M.t + PH / 2, transform: `rotate(-90 12 ${M.t + PH / 2})`, 'text-anchor': 'middle', 'font-size': 11, fill: cols.ink3 }, 'score (logit)'));
      // current-tile highlight
      if (cursor < NF) svg.append(s('rect', { x: xc(cursor) - band / 2, y: M.t, width: band, height: PH, fill: cols.panel }));
      // bars
      const bar = (k, v, fill) => {
        const x0 = xc(k) - bw / 2, y0 = y(lo), y1 = y(v), r = Math.min(3, bw / 2, (y0 - y1) / 2);
        return s('path', { d: `M${x0},${y0}V${y1 + r}Q${x0},${y1} ${x0 + r},${y1}H${x0 + bw - r}Q${x0 + bw},${y1} ${x0 + bw},${y1 + r}V${y0}Z`, fill });
      };
      for (let c = 0; c < NF; c++) {
        const decided = c < cursor;
        const p = bar(c, data.tmax[c], decided ? (keep[c] ? cols.s1 : cols.skip) : cols.skip);
        if (!decided) p.setAttribute('opacity', '0.35');
        p.addEventListener('pointermove', ev => {
          const lines = [`Far tile ${c}${c === 0 ? ' (attention sink)' : data.ev.has(c) ? ' (evidence)' : data.dis.has(c) ? ' (distractor)' : ''}`, `tile max score: ${data.tmax[c].toFixed(2)}`];
          if (c === 0) lines.push('first far tile: always kept (no running max yet)');
          else lines.push(`threshold: ${(ubefore[c] + logLam).toFixed(2)} = running max ${ubefore[c].toFixed(2)} + log λ`, decided ? (keep[c] ? 'computed' : 'skipped') : 'not visited yet');
          tip.show(ev, lines);
        });
        p.addEventListener('pointerleave', () => tip.hide());
        svg.append(p);
      }
      data.local.forEach((row, t) => {
        const p = bar(NF + t, Math.max(...row), cols.s3);
        p.addEventListener('pointermove', ev => tip.show(ev, [`Local window tile ${t}`, `tile max score: ${Math.max(...row).toFixed(2)}`, 'always computed, at native positions']));
        p.addEventListener('pointerleave', () => tip.hide());
        svg.append(p);
      });
      // running max (solid) and threshold (dashed), as steps over visited tiles
      let dU = '', dT = '';
      for (let c = 1; c < Math.min(cursor + 1, NF); c++) {
        const x0 = xc(c) - band / 2, x1 = xc(c) + band / 2, u = ubefore[c];
        dU += `${dU ? 'L' : 'M'}${x0},${y(u)}H${x1}`;
        dT += `${dT ? 'L' : 'M'}${x0},${y(u + logLam)}H${x1}`;
      }
      if (dT) svg.append(s('path', { d: dT, fill: 'none', stroke: cols.ink3, 'stroke-width': 1.5, 'stroke-dasharray': '6 4' }));
      if (dU) svg.append(s('path', { d: dU, fill: 'none', stroke: cols.ink, 'stroke-width': 2, 'stroke-linejoin': 'round' }));
      // baseline + x labels
      svg.append(s('line', { x1: M.l, x2: VW - M.r, y1: y(lo), y2: y(lo), stroke: cols.axis, 'stroke-width': 1 }));
      svg.append(s('text', { x: xc(0), y: y(lo) + 14, 'text-anchor': 'middle', 'font-size': 10, fill: cols.ink3 }, 'sink'));
      svg.append(s('text', { x: M.l, y: VH - 10, 'font-size': 11, fill: cols.ink3 }, 'far key tiles, in the order FlashAttention visits them →'));
      svg.append(s('text', { x: xc(NF + NL / 2 - 0.5), y: VH - 10, 'text-anchor': 'middle', 'font-size': 11, fill: cols.ink3 }, 'local window'));

      // readouts for the decided prefix
      const decided = keep.slice(0, cursor);
      const skipped = decided.filter(k => !k).length;
      const m = metrics(keep.map((k, c) => c < cursor ? k : true));
      kv.replaceChildren(
        h('span', { class: 'k' }, 'Far tiles skipped'), h('span', { class: 'v' }, `${skipped} of ${cursor ? cursor : 0} visited${cursor ? ` (${pct(skipped / cursor)})` : ''}`),
        h('span', { class: 'k' }, 'Attention mass dropped'), h('span', { class: 'v' }, pct(m.dropped, 2)),
        h('span', { class: 'k' }, 'Output error vs dense'), h('span', { class: 'v' }, pct(m.err, 2) + '  (‖ô − o‖ / ‖o‖)'),
        h('span', { class: 'k' }, 'Evidence tiles kept'), h('span', { class: 'v' }, `${[...data.ev].filter(t => t < cursor && keep[t]).length} of ${[...data.ev].filter(t => t < cursor).length} visited`));
      if (cursor === 0) lastMsg = 'Press Step or Play to walk the loop. The local window is computed first, in full.';
      else if (cursor < NF || timer) {
        const c = cursor - 1;
        lastMsg = c === 0 ? 'Tile 0 (sink): first far tile, always kept. Its high score sets the running max.'
          : `Tile ${c}: max ${data.tmax[c].toFixed(2)} ${keep[c] ? '≥' : '<'} threshold ${(ubefore[c] + logLam).toFixed(2)} → ${keep[c] ? 'compute' : 'skip'}`;
      } else lastMsg = `Done: ${skipped} of ${NF} far tiles skipped. Drag λ to trade speed for accuracy.`;
      status.textContent = lastMsg;
    }
    gen(); calibrate(target); draw();
    return draw;
  }

  // =====================================================================
  // Shared: horizontal dumbbell / dot plot in SVG.
  // series: [{key, name, color, hollow}], rows: [{label, sub, <key>: value, right}]
  // =====================================================================
  function dotPlot(root, svg, tip, rows, series, opts) {
    const VW = 720, rowH = opts.rowH || 34, M = { l: opts.left || 150, r: opts.rightW || 64, t: 24, b: 34 };
    const VH = M.t + rows.length * rowH + M.b;
    svg.setAttribute('viewBox', `0 0 ${VW} ${VH}`); svg.setAttribute('width', VW);
    svg.replaceChildren();
    const c = k => cssv(root, k);
    const x = v => M.l + (VW - M.l - M.r) * (v - opts.min) / (opts.max - opts.min);
    for (let v = opts.min; v <= opts.max + 1e-9; v += opts.step) {
      svg.append(s('line', { x1: x(v), x2: x(v), y1: M.t - 6, y2: VH - M.b, stroke: c('--rule') }));
      svg.append(s('text', { x: x(v), y: VH - M.b + 15, 'text-anchor': 'middle', 'font-size': 11, fill: c('--ink-3') }, v));
    }
    svg.append(s('text', { x: M.l, y: VH - 3, 'font-size': 11, fill: c('--ink-3') }, opts.xlabel));
    const cols = v => { const a = [].concat(v); return a.map((t, k) => [t, VW - 4 - (a.length - 1 - k) * 70]); };   // one or more right-hand columns
    if (opts.rightHead) cols(opts.rightHead).forEach(([t, tx]) => svg.append(s('text', { x: tx, y: M.t - 10, 'text-anchor': 'end', 'font-size': 11, fill: c('--ink-3') }, t)));
    rows.forEach((r, i) => {
      const cy = M.t + i * rowH + rowH / 2;
      if (r.groupStart && i > 0) svg.append(s('line', { x1: 0, x2: VW, y1: cy - rowH / 2, y2: cy - rowH / 2, stroke: c('--rule') }));
      const vals = series.map(se => r[se.key]).filter(v => v !== null && v !== undefined);
      svg.append(s('line', { x1: x(Math.min(...vals)), x2: x(Math.max(...vals)), y1: cy, y2: cy, stroke: c('--axis'), 'stroke-width': 2 }));
      svg.append(s('text', { x: M.l - 12, y: cy + (r.sub ? -2 : 4), 'text-anchor': 'end', 'font-size': 12, fill: c('--ink') }, r.label));
      if (r.sub) svg.append(s('text', { x: M.l - 12, y: cy + 12, 'text-anchor': 'end', 'font-size': 10.5, fill: c('--ink-3') }, r.sub));
      if (r.right) cols(r.right).forEach(([t, tx]) => svg.append(s('text', { x: tx, y: cy + 4, 'text-anchor': 'end', 'font-size': 12, 'font-weight': 600, fill: c('--ink-2') }, t)));
      [...series].sort((p, q) => (p.hollow ? 1 : 0) - (q.hollow ? 1 : 0)).forEach(se => {
        const v = r[se.key]; if (v === null || v === undefined) return;
        const dot = se.hollow
          ? s('circle', { cx: x(v), cy, r: 6, fill: 'none', stroke: c(se.color), 'stroke-width': 2 })
          : s('circle', { cx: x(v), cy, r: 5.5, fill: c(se.color), stroke: c('--surface'), 'stroke-width': 2 });
        const hit = s('circle', { cx: x(v), cy, r: 11, fill: 'transparent' });
        hit.addEventListener('pointermove', ev => tip.show(ev, [`${se.name}: ${v.toFixed(opts.digits ?? 2)}`, r.label + (r.sub ? ' · ' + r.sub : ''), ...(opts.extra ? opts.extra(r, se) : [])]));
        hit.addEventListener('pointerleave', () => tip.hide());
        svg.append(dot, hit);
      });
    });
  }
  const legendItem = (name, color, hollow) => h('span', {}, h('span', { class: 'sw', style: hollow ? `background:transparent;border:2px solid var(${color});width:9px;height:9px` : `background:var(${color})` }), name);
  const signed = (v, d = 2) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(d);

  // =====================================================================
  // 3. PROBE: what Pick skips in Qwen3-8B, deciding on mapped vs original scores
  // =====================================================================
  function probeWidget(root) {
    root.append(h('p', { class: 'w-sub' }, 'Loading probe data…'));
    let D = null, L = '128k', arm = 'A', pinned = [17, 3], hover = null, tip = null;
    const CW = 9, CH = 8, HP = { l: 30, t: 18 };
    let hm, hctx, curve, hist, curveLegend, grad, massBox;
    fetch('assets/data/probe_qwen3_8b.json').then(r => r.json()).then(j => {
      D = j;
      for (const l of Object.keys(D)) for (const a of ['A', 'B']) D[l][a].distBytes = Uint8Array.from(atob(D[l][a].dist_heads), ch => ch.charCodeAt(0));
      build();
    }).catch(() => { root.replaceChildren(h('p', { class: 'w-sub' }, 'Could not load assets/data/probe_qwen3_8b.json.')); });
    const cur = () => D[L][arm];
    const HW = () => HP.l + cur().heads * CW + 4, HH = () => HP.t + cur().layers * CH + 4;

    function build() {
      [hm, hctx] = makeCanvas(HW(), HH());
      curve = s('svg', { class: 'chart', viewBox: '0 0 380 290', width: 330, role: 'img', 'aria-label': 'Fraction of far tiles skipped by query-key distance' });
      hist = s('svg', { class: 'chart', viewBox: '0 0 360 160', width: 360, role: 'img', 'aria-label': 'Share of heads by fraction of far tiles skipped, for both decision rules' });
      curveLegend = h('div', { class: 'legend', style: 'margin:0 0 2px' });
      grad = h('span', { class: 'gradbar' });
      massBox = h('div', { class: 'kv', style: 'margin-top:12px' });
      root.replaceChildren(
        h('p', { class: 'w-title' }, 'What Pick skips in Qwen3-8B, and which scores it should look at'),
        h('p', { class: 'w-sub' }, 'Qwen3-8B base with the Jet-Long map, 30 PG-19 books, one threshold set for 50% overall sparsity under each rule. Only far tiles (outside the 2K local window) are tested. Hover over a head to see how its skipping changes with distance; click to pin it.'),
        h('div', { class: 'w-controls' },
          h('span', {}, h('span', { class: 'w-label' }, 'Context'), seg('Context length', [{ value: '64k', label: '64K' }, { value: '128k', label: '128K' }], L, v => { L = v; draw(); })),
          h('span', {}, h('span', { class: 'w-label' }, 'Decide on'), seg('Decision scores', [{ value: 'A', label: 'scores under the map (PickPack)' }, { value: 'B', label: 'original positions' }], arm, v => { arm = v; draw(); }))),
        h('div', { class: 'w-row' },
          h('div', {}, h('div', { class: 'w-label', style: 'margin:0 0 4px' }, 'Fraction of far tiles skipped, per head'), hm,
            h('div', { class: 'legend', style: 'margin-top:6px' }, 'computed', grad, 'skipped')),
          h('div', { style: 'max-width:340px' }, curveLegend, curve)),
        h('div', { class: 'w-row', style: 'margin-top:10px' },
          h('div', {}, h('div', { class: 'w-label' }, 'Share of the 1,152 heads, by fraction of far tiles skipped'), hist),
          h('div', { class: 'w-col' }, massBox)));
      tip = tooltip(root);
      hm.style.cursor = 'pointer';
      hm.addEventListener('pointermove', ev => {
        const cc = heatCell(ev);
        if (!cc) { tip.hide(); if (hover) { hover = null; draw(); } return; }
        tip.show(ev, [`Layer ${cc[0]}, head ${cc[1]}`, `skips ${pct(cur().head_sparsity[cc[0]][cc[1]])} of far tiles`, 'click to pin']);
        if (!hover || hover[0] !== cc[0] || hover[1] !== cc[1]) { hover = cc; draw(); }
      });
      hm.addEventListener('pointerleave', () => { tip.hide(); hover = null; draw(); });
      hm.addEventListener('click', ev => { const cc = heatCell(ev); if (cc) { pinned = cc; draw(); } });
      draw();
    }
    function heatCell(ev) {
      const d = cur();
      const [x, y] = localXY(ev, hm, HW(), HH());
      const hd = Math.floor((x - HP.l) / CW), ly = Math.floor((y - HP.t) / CH);
      return (hd >= 0 && hd < d.heads && ly >= 0 && ly < d.layers) ? [ly, hd] : null;
    }
    const headCurve = (d, ly, hd) => Array.from({ length: d.dist_edges.length }, (_, b) => d.distBytes[(ly * d.heads + hd) * d.dist_edges.length + b] / 250);

    function draw() {
      const d = cur(), col = ramp(root), c = k => cssv(root, k);
      grad.style.background = gradientCss(root);
      hctx.clearRect(0, 0, HW(), HH());
      for (let ly = 0; ly < d.layers; ly++) for (let hd = 0; hd < d.heads; hd++) {
        hctx.fillStyle = col(d.head_sparsity[ly][hd]);
        hctx.fillRect(HP.l + hd * CW, HP.t + ly * CH, CW - 1, CH - 1);
      }
      hctx.fillStyle = c('--ink-3'); hctx.font = '10px system-ui, sans-serif'; hctx.textBaseline = 'middle';
      hctx.textAlign = 'right';
      for (const ly of [0, 10, 20, 30, 35]) hctx.fillText(ly, HP.l - 5, HP.t + ly * CH + CH / 2);
      hctx.textAlign = 'left'; hctx.fillText('head →', HP.l, 8);
      hctx.save(); hctx.translate(6, HP.t); hctx.rotate(Math.PI / 2); hctx.fillText('layer →', 0, 0); hctx.restore();
      const ring = (cell, color, w) => { hctx.strokeStyle = color; hctx.lineWidth = w; hctx.strokeRect(HP.l + cell[1] * CW - 1, HP.t + cell[0] * CH - 1, CW + 1, CH + 1); };
      ring(pinned, c('--ink'), 2);
      if (hover) ring(hover, c('--ink-3'), 1.5);

      // distance curves
      const VW = 380, VH = 290, M = { l: 40, r: 10, t: 12, b: 40 };
      const xmax = d.dist_edges[d.dist_edges.length - 1][1];
      const x = v => M.l + (VW - M.l - M.r) * v / xmax, y = v => M.t + (VH - M.t - M.b) * (1 - v);
      curve.replaceChildren();
      for (let v = 0; v <= 1.0001; v += 0.25) {
        curve.append(s('line', { x1: M.l, x2: VW - M.r, y1: y(v), y2: y(v), stroke: v === 0 ? c('--axis') : c('--rule') }));
        curve.append(s('text', { x: M.l - 6, y: y(v) + 4, 'text-anchor': 'end', 'font-size': 10, fill: c('--ink-3') }, pct(v)));
      }
      const len = D[L].length;
      for (let v = 0; v <= len; v += len / 4) curve.append(s('text', { x: x(v), y: VH - M.b + 15, 'text-anchor': 'middle', 'font-size': 10, fill: c('--ink-3') }, tok(v)));
      curve.append(s('text', { x: M.l, y: VH - 6, 'font-size': 11, fill: c('--ink-3') }, 'distance between query and key (tokens) →'));
      const mid = d.dist_edges.map(e => (e[0] + e[1]) / 2);
      const path = (vals, color, w) => curve.append(s('path', { d: vals.map((v, i) => (i ? 'L' : 'M') + x(mid[i]).toFixed(1) + ',' + y(v).toFixed(1)).join(''), fill: 'none', stroke: color, 'stroke-width': w, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
      const show = hover || pinned;
      path(headCurve(d, show[0], show[1]), c('--ink-3'), 1.5);
      path(D[L].B.dist_all, c('--s2'), 2);
      path(D[L].A.dist_all, c('--s1'), 2);
      curveLegend.replaceChildren(
        legendItem('all heads, scores under the map', '--s1'),
        legendItem('all heads, original positions', '--s2'),
        h('span', {}, h('span', { class: 'line', style: `border-top:1.5px solid ${c('--ink-3')}` }), `layer ${show[0]}, head ${show[1]} (${arm === 'A' ? 'map' : 'original'})`));

      // grouped histogram: both rules side by side
      hist.replaceChildren();
      const labels = ['<10%', '10–30%', '30–50%', '50–70%', '70–90%', '≥90%'];
      const base = 124, top = 16, maxv = 0.3, bw = 18;
      hist.append(s('line', { x1: 6, x2: 354, y1: base, y2: base, stroke: c('--axis') }));
      labels.forEach((lab, i) => {
        const gx = 14 + i * 57;
        [['A', '--s1'], ['B', '--s2']].forEach(([a, color], k) => {
          const v = D[L][a].bands[i], hgt = (base - top) * v / maxv, x0 = gx + k * (bw + 2), r = Math.min(4, hgt / 2);
          const p = s('path', { d: `M${x0},${base}V${base - hgt + r}Q${x0},${base - hgt} ${x0 + r},${base - hgt}H${x0 + bw - r}Q${x0 + bw},${base - hgt} ${x0 + bw},${base - hgt + r}V${base}Z`, fill: c(color) });
          p.addEventListener('pointermove', ev => tip.show(ev, [`${pct(v, 1)} of heads`, `skip ${lab} of their far tiles`, a === 'A' ? 'deciding on scores under the map' : 'deciding on original positions']));
          p.addEventListener('pointerleave', () => tip.hide());
          hist.append(p);
          hist.append(s('text', { x: x0 + bw / 2, y: base - hgt - 4, 'text-anchor': 'middle', 'font-size': 9.5, fill: c('--ink-2') }, Math.round(v * 100)));
        });
        hist.append(s('text', { x: gx + bw + 1, y: base + 14, 'text-anchor': 'middle', 'font-size': 10, fill: c('--ink-3') }, lab));
      });
      hist.append(s('text', { x: 6, y: 154, 'font-size': 10, fill: c('--ink-3') }, '% of heads (blue: under the map, orange: original positions)'));
      massBox.replaceChildren(
        h('span', { class: 'k' }, ''), h('span', { class: 'k' }, `${tok(len)} context`),
        h('span', { class: 'k' }, 'Average sparsity'), h('span', { class: 'v' }, `${pct(D[L].A.mean, 1)} map · ${pct(D[L].B.mean, 1)} original`),
        h('span', { class: 'k' }, 'Far attention mass dropped'), h('span', { class: 'v' }, `${pct(D[L].A.dropped_mass, 1)} map · ${pct(D[L].B.dropped_mass, 1)} original`),
        h('span', { class: 'k' }, 'Sink tile skipped'), h('span', { class: 'v' }, `${pct(D[L].A.sink_skipped)} · ${pct(D[L].B.sink_skipped)}`),
        h('span', { class: 'k' }, 'Extra QKᵀ pass'), h('span', { class: 'v' }, 'none · one more'));
    }
    return () => { if (D) draw(); };
  }

  // =====================================================================
  // 4. ANYPACK: Pack alone vs Pick ∘ Pack vs Pick ∘ Pack + LogN, across maps and model sizes.
  // Pack is always without LogN, as in the paper's Tables 1 and 2. Rows: [label, sub, pack, pick, pick + LogN]; null = not run.
  // =====================================================================
  const ANY = {
    maps: {
      note: 'Qwen3-8B base (trained on 32K), all 13 RULER tasks, Pick at 50% sparsity. Pack alone is without LogN. The 1K and 4K windows were not run with LogN.',
      min: 60, max: 90, step: 5, xlabel: 'RULER-13 accuracy',
      lengths: {
        '64K': [['Jet-Long', 'local window 2K', 84.17, 84.71, 85.77], ['Jet-Long', 'local window 1K', 83.95, 84.43, null], ['Jet-Long', 'local window 4K', 82.06, 82.67, null], ['Three-region', '', 77.82, 78.03, 75.79], ['DCA', '', 69.42, 69.29, 69.52]],
        '128K': [['Jet-Long', 'local window 2K', 70.00, 72.05, 78.88], ['Jet-Long', 'local window 1K', 69.59, 71.89, null], ['Jet-Long', 'local window 4K', 70.58, 72.28, null], ['Three-region', '', 65.71, 67.17, 66.17], ['DCA', '', 64.47, 64.43, 62.98]]
      }
    },
    sizes: {
      note: 'Qwen3 base models (trained on 32K), four hard RULER tasks (MK2, VT, FWE, QA1), Jet-Long map, Pick at 47–50% sparsity. Pack alone is without LogN.',
      min: 45, max: 90, step: 5, xlabel: 'RULER-4 accuracy',
      lengths: {
        '64K': [['Qwen3-1.7B', '', 62.98, 64.05, 63.12], ['Qwen3-4B', '', 76.98, 75.88, 79.77], ['Qwen3-8B', '', 82.70, 84.02, 83.80], ['Qwen3-14B', '', 84.22, 85.08, 85.02]],
        '128K': [['Qwen3-1.7B', '', 47.30, 49.27, 56.08], ['Qwen3-4B', '', 59.30, 60.55, 69.83], ['Qwen3-8B', '', 71.58, 74.15, 79.90], ['Qwen3-14B', '', 79.45, 80.72, 83.50]]
      }
    }
  };
  function anypackWidget(root) {
    let view = 'maps', L = '128K';
    const tip = tooltip(root);
    const svg = s('svg', { class: 'chart', role: 'img', 'aria-label': 'Accuracy of Pack alone, Pick on top of Pack, and Pick on top of Pack with LogN scaling' });
    const note = h('p', { class: 'w-sub', style: 'margin:0 0 6px' });
    const series = [{ key: 'pack', name: 'Pack alone (dense)', color: '--s1', hollow: true }, { key: 'pick', name: 'Pick ∘ Pack', color: '--s1' }, { key: 'logn', name: 'Pick ∘ Pack + LogN', color: '--s2' }];
    root.append(
      h('p', { class: 'w-title' }, 'Adding Pick on top of a Pack recipe'),
      h('div', { class: 'w-controls' },
        seg('View', [{ value: 'maps', label: 'Position maps' }, { value: 'sizes', label: 'Model sizes' }], view, v => { view = v; draw(); }),
        h('span', {}, h('span', { class: 'w-label' }, 'Context'), seg('Context length', [{ value: '64K', label: '64K' }, { value: '128K', label: '128K' }], L, v => { L = v; draw(); }))),
      note,
      h('div', { class: 'legend' }, series.map(se => legendItem(se.name, se.color, se.hollow))),
      svg);
    function draw() {
      const cfg = ANY[view];
      note.textContent = cfg.note + " Right: change from Pack alone.";
      const rows = cfg.lengths[L].map(([label, sub, pack, pick, logn]) => ({ label, sub, pack, pick, logn, right: [signed(pick - pack), logn === null ? '–' : signed(logn - pack)] }));
      dotPlot(root, svg, tip, rows, series, { min: cfg.min, max: cfg.max, step: cfg.step, xlabel: cfg.xlabel, rightHead: ['Pick', 'Pick + LogN'], left: 130, rightW: 136, rowH: 36, digits: 2 });
    }
    draw();
    return draw;
  }

  // =====================================================================
  // 5. DIAL: sparsity sweep, accuracy change and prefill time (Qwen3, no LogN)
  // =====================================================================
  // accuracy: wt-jet-blasst/accuracy_stats.json (A100, 4 RULER-hard tasks x 100 rows, Jet-Long, no LogN)
  // time: QWEN3_SPARSITY_SWEEP_STATUS.md, H100 prefill ms per query, same model and length
  const DIAL = {
    '8B · 128K': { acc: [71.18, 70.35, 72.13, 72.78, 73.73, 74.73, 74.87, 75.78, 75.12], se: [1.85, 1.88, 1.83, 1.81, 1.79, 1.74, 1.70, 1.66, 1.64], d: [0, -0.83, 0.95, 1.60, 2.55, 3.55, 3.68, 4.60, 3.93], dse: [0, 0.85, 0.83, 0.94, 1.13, 1.21, 1.36, 1.37, 1.60], ms: [15493.5, 14812.4, 14296.1, 13824.5, 13354.2, 12862.1, 12406.5, 12003.4, 11559.9] },
    '8B · 64K': { acc: [82.33, 82.28, 83.17, 82.88, 83.62, 84.47, 84.77, 83.55, 80.57], se: [1.57, 1.55, 1.56, 1.55, 1.50, 1.43, 1.42, 1.48, 1.52], d: [0, -0.05, 0.83, 0.55, 1.28, 2.13, 2.43, 1.22, -1.77], dse: [0, 0.61, 0.52, 0.59, 0.74, 0.96, 0.89, 1.08, 1.16], ms: [5031.5, 4879.4, 4766.2, 4663.0, 4555.6, 4451.0, 4352.8, 4249.5, 4133.5] },
    '1.7B · 128K': { acc: [47.27, 48.58, 47.67, 47.95, 48.70, 49.88, 49.42, 47.57, 45.27], se: [1.75, 1.76, 1.73, 1.76, 1.78, 1.76, 1.72, 1.71, 1.58], d: [0, 1.32, 0.40, 0.68, 1.43, 2.62, 2.15, 0.30, -2.00], dse: [0, 0.76, 0.78, 0.83, 0.90, 1.10, 1.38, 1.54, 1.73], ms: [5743.0, 5474.1, 5261.1, 5073.7, 4905.9, 4729.1, 4572.8, 4404.8, 4208.0] },
    '1.7B · 64K': { acc: [63.65, 61.77, 62.77, 63.72, 64.02, 65.98, 63.13, 61.27, 59.85], se: [1.90, 1.91, 1.93, 1.91, 1.90, 1.88, 1.87, 1.88, 1.80], d: [0, -1.88, -0.88, 0.07, 0.37, 2.33, -0.52, -2.38, -3.80], dse: [0, 1.06, 1.08, 1.07, 1.01, 1.30, 1.55, 1.69, 1.74], ms: [1786.5, 1744.8, 1699.2, 1661.2, 1632.7, 1589.4, 1554.4, 1517.4, 1477.9] }
  };
  function dialWidget(root) {
    let cell = '8B · 128K';
    const tip = tooltip(root);
    const svg = s('svg', { class: 'chart', viewBox: '0 0 720 400', width: 720, role: 'img', 'aria-label': 'Accuracy change and prefill time versus sparsity' });
    const summary = h('div', { class: 'w-status' });
    const legendAll = h('div', { class: 'legend' });
    root.append(
      h('p', { class: 'w-title' }, 'Turning the sparsity knob: accuracy and prefill time'),
      h('p', { class: 'w-sub' }, 'Qwen3 base, Jet-Long map, no LogN. Accuracy: four hard RULER tasks × 100 prompts, change from no skipping (S = 0) with ±1 paired standard error; filled markers are significant at 95%. Time: prefill per query on an H100, same kernel.'),
      h('div', { class: 'w-controls' }, h('span', {}, h('span', { class: 'w-label' }, 'Model · context'), seg('Model and context', Object.keys(DIAL).map(k => ({ value: k, label: k })).concat([{ value: 'all', label: 'All four' }]), cell, v => { cell = v; draw(); }))),
      legendAll, svg, summary);
    // all four model/length cells on shared axes (no error bars; markers still show significance)
    const ALL_COLORS = { '8B · 128K': '--s1', '8B · 64K': '--s2', '1.7B · 128K': '--s3', '1.7B · 64K': '--s4' };
    function drawAll() {
      const c = k => cssv(root, k), S = DIAL['8B · 128K'].acc.map((_, i) => i / 10), keys = Object.keys(DIAL);
      svg.replaceChildren();
      const M = { l: 56, r: 16 }, VW = 720;
      const x = sv => M.l + (VW - M.l - M.r) * (sv + 0.05) / 0.9;
      const T = { t: 26, b: 200 }, dmin = -6, dmax = 7;
      const yt = v => T.t + (T.b - T.t) * (dmax - v) / (dmax - dmin);
      svg.append(s('text', { x: 0, y: 12, 'font-size': 11, fill: c('--ink-3') }, 'Accuracy change vs S = 0 (points)'));
      for (let v = -6; v <= 6; v += 2) {
        svg.append(s('line', { x1: M.l, x2: VW - M.r, y1: yt(v), y2: yt(v), stroke: v === 0 ? c('--axis') : c('--rule'), 'stroke-width': 1 }));
        svg.append(s('text', { x: M.l - 8, y: yt(v) + 4, 'text-anchor': 'end', 'font-size': 10.5, fill: c('--ink-3') }, (v > 0 ? '+' : '') + v));
      }
      const B = { t: 252, b: 364 }, smin = 1.0, smax = 1.4;
      const yb = v => B.b - (B.b - B.t) * (v - smin) / (smax - smin);
      svg.append(s('text', { x: 0, y: B.t - 14, 'font-size': 11, fill: c('--ink-3') }, 'Prefill speedup over S = 0'));
      for (let v = 1.0; v <= 1.4001; v += 0.1) {
        svg.append(s('line', { x1: M.l, x2: VW - M.r, y1: yb(v), y2: yb(v), stroke: v < 1.001 ? c('--axis') : c('--rule'), 'stroke-width': 1 }));
        svg.append(s('text', { x: M.l - 8, y: yb(v) + 4, 'text-anchor': 'end', 'font-size': 10.5, fill: c('--ink-3') }, v.toFixed(1) + '×'));
      }
      keys.forEach(k => {
        const D = DIAL[k], color = c(ALL_COLORS[k]);
        svg.append(s('path', { d: D.d.map((v, i) => (i ? 'L' : 'M') + x(S[i]) + ',' + yt(v)).join(''), fill: 'none', stroke: color, 'stroke-width': 2, 'stroke-linejoin': 'round' }));
        svg.append(s('path', { d: D.ms.map((ms, i) => (i ? 'L' : 'M') + x(S[i]) + ',' + yb(D.ms[0] / ms)).join(''), fill: 'none', stroke: color, 'stroke-width': 2, 'stroke-linejoin': 'round' }));
      });
      keys.forEach(k => {
        const D = DIAL[k], color = c(ALL_COLORS[k]);
        D.d.forEach((v, i) => {
          const sig = i > 0 && Math.abs(v) > 1.96 * D.dse[i];
          svg.append(i > 0 && !sig
            ? s('circle', { cx: x(S[i]), cy: yt(v), r: 4, fill: c('--surface'), stroke: color, 'stroke-width': 2 })
            : s('circle', { cx: x(S[i]), cy: yt(v), r: 4.5, fill: color, stroke: c('--surface'), 'stroke-width': 1.5 }));
        });
      });
      S.forEach(sv => svg.append(s('text', { x: x(sv), y: B.b + 16, 'text-anchor': 'middle', 'font-size': 11, fill: c('--ink-3') }, pct(sv))));
      svg.append(s('text', { x: M.l, y: B.b + 32, 'font-size': 11, fill: c('--ink-3') }, 'fraction of far tiles skipped (S) →'));
      S.forEach((sv, i) => {
        const hit = s('rect', { x: x(sv) - 30, y: T.t, width: 60, height: B.b - T.t, fill: 'transparent' });
        hit.addEventListener('pointermove', ev => tip.show(ev, [`S = ${pct(sv)}`, ...keys.map(k => {
          const D = DIAL[k], sig = i > 0 && Math.abs(D.d[i]) > 1.96 * D.dse[i];
          return `${k}: ${i ? signed(D.d[i]) + (sig ? '*' : '') : '0'} pts, ${(D.ms[0] / D.ms[i]).toFixed(2)}×`;
        }), i ? '* significant at 95%' : '']));
        hit.addEventListener('pointerleave', () => tip.hide());
        svg.append(hit);
      });
      summary.textContent = 'Speedup depends on context length, not model size: 1.21–1.22× at 64K and 1.34–1.36× at 128K by S = 80%. Accuracy gains are largest and last longest for 8B at 128K.';
    }
    function draw() {
      legendAll.style.display = cell === 'all' ? '' : 'none';
      if (cell === 'all') { legendAll.replaceChildren(...Object.keys(DIAL).map(k => legendItem(k, ALL_COLORS[k])), h('span', {}, 'hollow = not significant')); drawAll(); return; }
      const D = DIAL[cell], c = k => cssv(root, k), S = D.acc.map((_, i) => i / 10);
      svg.replaceChildren();
      const M = { l: 56, r: 16 }, VW = 720;
      const x = sv => M.l + (VW - M.l - M.r) * (sv + 0.05) / 0.9;
      // top panel: accuracy change
      const T = { t: 26, b: 200 }, dmin = -6, dmax = 7;
      const yt = v => T.t + (T.b - T.t) * (dmax - v) / (dmax - dmin);
      svg.append(s('text', { x: 0, y: 12, 'font-size': 11, fill: c('--ink-3') }, 'Accuracy change vs S = 0 (points)'));
      for (let v = -6; v <= 6; v += 2) {
        svg.append(s('line', { x1: M.l, x2: VW - M.r, y1: yt(v), y2: yt(v), stroke: v === 0 ? c('--axis') : c('--rule'), 'stroke-width': 1 }));
        svg.append(s('text', { x: M.l - 8, y: yt(v) + 4, 'text-anchor': 'end', 'font-size': 10.5, fill: c('--ink-3') }, (v > 0 ? '+' : '') + v));
      }
      const pts = [];
      D.d.forEach((v, i) => {
        if (i > 0) svg.append(s('line', { x1: x(S[i]), x2: x(S[i]), y1: yt(v - D.dse[i]), y2: yt(v + D.dse[i]), stroke: c('--s1'), 'stroke-width': 1.5 }));
        pts.push([x(S[i]), yt(v)]);
      });
      svg.append(s('path', { d: pts.map((p, i) => (i ? 'L' : 'M') + p[0] + ',' + p[1]).join(''), fill: 'none', stroke: c('--s1'), 'stroke-width': 2, 'stroke-linejoin': 'round' }));
      // bottom panel: prefill seconds per query
      const B = { t: 252, b: 364 }, tmax = Math.max(...D.ms) / 1000 * 1.15;
      const yb = v => B.b - (B.b - B.t) * v / tmax;
      svg.append(s('text', { x: 0, y: B.t - 14, 'font-size': 11, fill: c('--ink-3') }, 'Prefill time per query: seconds at S = 0, then speedup over S = 0'));
      svg.append(s('line', { x1: M.l, x2: VW - M.r, y1: B.b, y2: B.b, stroke: c('--axis') }));
      D.ms.forEach((ms, i) => {
        const sec = ms / 1000, bw = 24, x0 = x(S[i]) - bw / 2, top = yb(sec), r = 4;
        const p = s('path', { d: `M${x0},${B.b}V${top + r}Q${x0},${top} ${x0 + r},${top}H${x0 + bw - r}Q${x0 + bw},${top} ${x0 + bw},${top + r}V${B.b}Z`, fill: c('--s1'), opacity: i === 0 ? 0.45 : 1 });
        svg.append(p);
        svg.append(s('text', { x: x(S[i]), y: top - 5, 'text-anchor': 'middle', 'font-size': 10.5, fill: c('--ink-2') }, i === 0 ? sec.toFixed(1) + ' s' : (D.ms[0] / ms).toFixed(2) + '×'));
      });
      // x axis labels
      S.forEach(sv => svg.append(s('text', { x: x(sv), y: B.b + 16, 'text-anchor': 'middle', 'font-size': 11, fill: c('--ink-3') }, pct(sv))));
      svg.append(s('text', { x: M.l, y: B.b + 32, 'font-size': 11, fill: c('--ink-3') }, 'fraction of far tiles skipped (S) →'));
      // markers + hover columns on top
      D.d.forEach((v, i) => {
        const sig = i > 0 && Math.abs(v) > 1.96 * D.dse[i];
        svg.append(i > 0 && !sig
          ? s('circle', { cx: x(S[i]), cy: yt(v), r: 4.5, fill: c('--surface'), stroke: c('--s1'), 'stroke-width': 2 })
          : s('circle', { cx: x(S[i]), cy: yt(v), r: 5, fill: c('--s1'), stroke: c('--surface'), 'stroke-width': 2 }));
        const hit = s('rect', { x: x(S[i]) - 30, y: T.t, width: 60, height: B.b - T.t, fill: 'transparent' });
        hit.addEventListener('pointermove', ev => tip.show(ev, [
          `S = ${pct(S[i])}: ${D.acc[i].toFixed(2)} ± ${D.se[i].toFixed(2)}`,
          i ? `${signed(v)} ± ${D.dse[i].toFixed(2)} vs S = 0${sig ? ' (significant)' : ''}` : 'reference: nothing skipped',
          `${(D.ms[i] / 1000).toFixed(2)} s per query, ${(D.ms[0] / D.ms[i]).toFixed(2)}× faster`]));
        hit.addEventListener('pointerleave', () => tip.hide());
        svg.append(hit);
      });
      const best = D.d.indexOf(Math.max(...D.d));
      summary.textContent = `Best at S = ${pct(S[best])}: ${signed(D.d[best])} points and ${(D.ms[0] / D.ms[best]).toFixed(2)}× faster. At S = 80%: ${signed(D.d[8])} points, ${(D.ms[0] / D.ms[8]).toFixed(2)}× faster.`;
    }
    draw();
    return draw;
  }

  // =====================================================================
  // 6. RELEASED: Table 3 (released recipes) and Table 4 + Pack-only at 4M
  // =====================================================================
  const RELEASED = [
    { label: 'Qwen2.5-7B-Instruct', sub: 'YaRN ×4 · Needles · 128K', rel: 81.7, pp: 89.7, sp: 1.03 },
    { label: 'Qwen2.5-7B-Instruct', sub: 'YaRN ×4 · Needles · 256K', rel: 61.3, pp: 72.3, sp: 1.12 },
    { label: 'Qwen2.5-7B-Instruct-1M', sub: 'DCA · Needles · 512K', rel: 86.7, pp: 87.7, sp: 1.17 },
    { label: 'Qwen2.5-7B-Instruct-1M', sub: 'DCA · Needles · 1M', rel: 75.7, pp: 83.3, sp: 1.17 },
    { label: 'Qwen3.5-4B', sub: 'YaRN ×4 · LOFT · 1M', rel: 21.8, pp: 29.8, sp: 1.17 },
    { label: 'Qwen3.5-9B', sub: 'YaRN ×4 · LOFT · 1M', rel: 28.2, pp: 37.2, sp: 1.09 },
    { label: 'Qwen3.5-27B', sub: 'YaRN ×4 · LOFT · 1M', rel: 43.4, pp: 49.8, sp: 1.20 },
    { label: 'Qwen3.8-27B', sub: 'YaRN ×4 · QAMPARI · 1M', rel: 22.0, pp: 29.0, sp: 1.19 }
  ];
  const BEYOND = {
    lengths: ['1M', '2M', '4M'], speed: [1.09, 1.20, 1.22],
    metrics: {
      QAMPARI: { yarn: [45.8, 36.0, 22.4], pp: [49.6, 48.0, 34.0], pack: [null, null, 24.7], label: 'LOFT QAMPARI coverage (50 queries)' },
      Needles: { yarn: [70.8, 58.3, null], pp: [72.9, 75.0, null], pack: [null, null, null], label: 'Needle retrieval (passkey, multi-query, multi-value)' },
      'MQ+MV': { yarn: [56.3, 37.5, null], pp: [59.4, 62.5, null], pack: [null, null, null], label: 'Multi-query + multi-value retrieval' }
    }
  };
  function releasedWidget(root) {
    let view = 'released', metric = 'QAMPARI';
    const tip = tooltip(root);
    const svg = s('svg', { class: 'chart', role: 'img' });
    const sub = h('p', { class: 'w-sub' });
    const legend = h('div', { class: 'legend' });
    const metricBox = h('span', {}, h('span', { class: 'w-label' }, 'Benchmark'),
      seg('Benchmark', Object.keys(BEYOND.metrics).map(k => ({ value: k, label: k })), metric, v => { metric = v; draw(); }));
    root.append(
      h('p', { class: 'w-title' }, 'Replacing the recipe a model ships with'),
      h('div', { class: 'w-controls' },
        seg('View', [{ value: 'released', label: 'Released models, 128K–1M' }, { value: 'beyond', label: 'Qwen3.5-9B, 1M → 4M' }], view, v => { view = v; draw(); }),
        metricBox),
      sub, legend, svg);
    function draw() {
      metricBox.style.display = view === 'beyond' ? '' : 'none';
      if (view === 'released') {
        sub.textContent = 'The released recipe (YaRN ×4 or DCA, dense attention) against PickPack (Jet-Long map + Pick + LogN), without training. Speedup per query over dense attention, on H100 GPUs.';
        legend.replaceChildren(legendItem('Released recipe', '--base'), legendItem('PickPack', '--s1'));
        svg.setAttribute('aria-label', 'Released recipe vs PickPack accuracy');
        dotPlot(root, svg, tip, RELEASED.map(r => ({ ...r, right: r.sp.toFixed(2) + '×' })),
          [{ key: 'rel', name: 'Released recipe', color: '--base' }, { key: 'pp', name: 'PickPack', color: '--s1' }],
          { min: 0, max: 100, step: 20, xlabel: 'accuracy (%)', rightHead: 'speedup', left: 170, rowH: 36, digits: 1,
            extra: (r, se) => se.key === 'pp' ? [`${signed(r.pp - r.rel, 1)} points, ${r.sp.toFixed(2)}× faster`] : [] });
      } else drawBeyond();
    }
    function drawBeyond() {
      const m = BEYOND.metrics[metric];
      sub.textContent = 'Qwen3.5-9B, trained on 256K, extended 4×, 8× and 16×. YaRN uses a factor matched to each length. Timing on H200.';
      legend.replaceChildren(legendItem('YaRN (released recipe)', '--base'), legendItem('Jet-Long map alone (dense)', '--s1', true), legendItem('PickPack', '--s1'));
      svg.setAttribute('aria-label', m.label + ' vs context length');
      const VW = 720, VH = 300, M = { l: 50, r: 150, t: 20, b: 58 };
      svg.setAttribute('viewBox', `0 0 ${VW} ${VH}`); svg.setAttribute('width', VW);
      svg.replaceChildren();
      const c = k => cssv(root, k);
      const n = m.yarn.filter(v => v !== null).length;
      const x = i => M.l + (VW - M.l - M.r) * (i + 0.5) / 3;
      const y = v => M.t + (VH - M.t - M.b) * (1 - v / 80);
      for (let v = 0; v <= 80; v += 20) {
        svg.append(s('line', { x1: M.l, x2: VW - M.r, y1: y(v), y2: y(v), stroke: v === 0 ? c('--axis') : c('--rule') }));
        svg.append(s('text', { x: M.l - 8, y: y(v) + 4, 'text-anchor': 'end', 'font-size': 11, fill: c('--ink-3') }, v));
      }
      BEYOND.lengths.forEach((l, i) => {
        svg.append(s('text', { x: x(i), y: VH - M.b + 18, 'text-anchor': 'middle', 'font-size': 12, fill: c('--ink') }, l + ' tokens'));
        svg.append(s('text', { x: x(i), y: VH - M.b + 34, 'text-anchor': 'middle', 'font-size': 11, fill: c('--ink-3') }, `${(4 * 2 ** i)}× window · ${BEYOND.speed[i].toFixed(2)}× faster`));
      });
      svg.append(s('text', { x: M.l, y: 12, 'font-size': 11, fill: c('--ink-3') }, m.label));
      [['yarn', 'YaRN', '--base'], ['pp', 'PickPack', '--s1']].forEach(([key, name, color]) => {
        const pts = m[key].map((v, i) => v === null ? null : [x(i), y(v)]).filter(Boolean);
        svg.append(s('path', { d: pts.map((p, i) => (i ? 'L' : 'M') + p[0] + ',' + p[1]).join(''), fill: 'none', stroke: c(color), 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
        m[key].forEach((v, i) => {
          if (v === null) return;
          svg.append(s('circle', { cx: x(i), cy: y(v), r: 5, fill: c(color), stroke: c('--surface'), 'stroke-width': 2 }));
          const hit = s('circle', { cx: x(i), cy: y(v), r: 12, fill: 'transparent' });
          hit.addEventListener('pointermove', ev => tip.show(ev, [`${name}: ${v.toFixed(1)}`, `${BEYOND.lengths[i]} tokens`, key === 'pp' ? `${signed(v - m.yarn[i], 1)} vs YaRN` : '']));
          hit.addEventListener('pointerleave', () => tip.hide());
          svg.append(hit);
        });
        const last = m[key][n - 1];
        svg.append(s('text', { x: x(n - 1) + 12, y: y(last) + 4, 'font-size': 12, fill: c('--ink') }, `${name} ${last.toFixed(1)}`));
      });
      m.pack.forEach((v, i) => {
        if (v === null) return;
        svg.append(s('circle', { cx: x(i), cy: y(v), r: 5, fill: c('--surface'), stroke: c('--s1'), 'stroke-width': 2 }));
        svg.append(s('line', { x1: x(i) - 5, y1: y(v) + 5, x2: x(i) - 22, y2: y(v) + 24, stroke: c('--ink-3'), 'stroke-width': 1 }));
        svg.append(s('text', { x: x(i) - 26, y: y(v) + 32, 'text-anchor': 'end', 'font-size': 12, fill: c('--ink') }, `Jet-Long map alone ${v.toFixed(1)}`));
        const hit = s('circle', { cx: x(i), cy: y(v), r: 12, fill: 'transparent' });
        hit.addEventListener('pointermove', ev => tip.show(ev, [`Jet-Long map alone (dense): ${v.toFixed(1)}`, `${BEYOND.lengths[i]} tokens`, `Pick adds ${signed(m.pp[i] - v, 1)}; the map adds ${signed(v - m.yarn[i], 1)} over YaRN`]));
        hit.addEventListener('pointerleave', () => tip.hide());
        svg.append(hit);
      });
      if (n < 3) svg.append(s('text', { x: x(2), y: y(40), 'text-anchor': 'middle', 'font-size': 11, fill: c('--ink-3') }, 'not run at 4M'));
    }
    draw();
    return draw;
  }

  // ---------- mount ----------
  const REGISTRY = { grow: growWidget, pack: packWidget, pick: pickWidget, probe: probeWidget, anypack: anypackWidget, dial: dialWidget, released: releasedWidget };
  function mountAll(scope) {
    (scope || document).querySelectorAll('.widget[data-widget]').forEach(el => {
      const f = REGISTRY[el.dataset.widget];
      if (!f || el.dataset.mounted) return;
      el.dataset.mounted = '1';
      const redraw = f(el);
      if (redraw) redrawers.push(redraw);
    });
  }
  const mq = window.matchMedia('(prefers-color-scheme: dark)');
  (mq.addEventListener ? mq.addEventListener.bind(mq, 'change') : mq.addListener.bind(mq))(() => redrawers.forEach(f => f()));
  window.PickPackWidgets = { mountAll };
})();
