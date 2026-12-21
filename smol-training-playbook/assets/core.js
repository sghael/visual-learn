/* Shared engine: navigation, lab controls, chart helpers and a small 3D canvas renderer. No dependencies. */
(function () {
  'use strict';
  var S = (window.S = {});

  S.chapters = [
    ['index.html', 'Overview', 'The whole run on one page'],
    ['01-compass.html', 'The training compass', 'Should you train a model at all?'],
    ['02-ablations.html', 'Ablations and evaluation', 'Small experiments that decide big runs'],
    ['03-attention.html', 'Attention and embeddings', 'Where the memory goes at long context'],
    ['04-position.html', 'Position and long context', 'Rotations, missing encodings and masks'],
    ['05-moe.html', 'Experts, hybrids and tokenizers', 'Sparse models, linear attention, vocabularies'],
    ['06-optimization.html', 'Optimizers and hyperparameters', 'Learning rate, batch size and scaling laws'],
    ['07-data.html', 'Data curation', 'Mixtures and curricula'],
    ['08-marathon.html', 'The training marathon', 'Four mysteries on 384 GPUs'],
    ['09-post-training.html', 'Post-training', 'From text predictor to assistant'],
    ['10-infrastructure.html', 'Infrastructure', 'Inside the GPU and between them']
  ];
  S.source = 'https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook';

  /* ---------- small utilities ---------- */
  S.el = function (tag, cls, html) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html != null) e.innerHTML = html;
    return e;
  };
  S.clamp = function (v, a, b) { return Math.max(a, Math.min(b, v)); };
  S.lerp = function (a, b, k) { return a + (b - a) * k; };
  S.rng = function (seed) { // mulberry32: deterministic pseudo-random numbers in [0, 1)
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      var t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  };
  S.gauss = function (r) { return Math.sqrt(-2 * Math.log(1 - r() + 1e-12)) * Math.cos(6.283185307 * r()); };
  S.fmt = function (n, d) { // compact number: 2.36M, 11T
    if (!isFinite(n)) return '∞';
    var a = Math.abs(n), u = [[1e12, 'T'], [1e9, 'B'], [1e6, 'M'], [1e3, 'k']];
    for (var i = 0; i < u.length; i++) if (a >= u[i][0]) return S.num(n / u[i][0], d == null ? 2 : d) + u[i][1];
    return S.num(n, d == null ? 2 : d);
  };
  S.num = function (n, d) { // up to d decimals, no trailing zeros
    var s = Number(n).toFixed(d == null ? 2 : d);
    return s.indexOf('.') >= 0 ? s.replace(/\.?0+$/, '') : s;
  };
  S.comma = function (n) { return Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ','); };

  /* ---------- theme ---------- */
  var theme = null;
  S.t = function () {
    if (theme) return theme;
    var cs = getComputedStyle(document.documentElement);
    var g = function (n, d) { var v = cs.getPropertyValue(n).trim(); return /^#[0-9a-f]{6}$/i.test(v) ? v : d; };
    theme = {
      ink: g('--ink', '#1c1b18'), mut: g('--ink-2', '#57544c'), line: g('--rule', '#e2ded3'),
      bg: g('--paper', '#fcfbf7'), panel: g('--paper', '#fcfbf7'), soft: g('--soft', '#e9e5da'),
      good: g('--c-green', '#23765b'), bad: g('--c-red', '#b8433a'), warn: g('--warn', '#8a6a10'),
      c: ['blue:#2f6ea6', 'orange:#ae5019', 'green:#23765b', 'gold:#b8901f', 'sky:#6ea8d6', 'grey:#a8a396', 'purple:#6a51a3', 'red:#b8433a'].map(function (d) { d = d.split(':'); return g('--c-' + d[0], d[1]); })
    };
    return theme;
  };
  S.hex = function (h) { var n = parseInt(h.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; };
  S.rgba = function (h, a) { var c = S.hex(h); return 'rgba(' + c[0] + ',' + c[1] + ',' + c[2] + ',' + a + ')'; };
  S.mix = function (h1, h2, k) {
    var a = S.hex(h1), b = S.hex(h2);
    return '#' + [0, 1, 2].map(function (i) { return ('0' + Math.round(a[i] + (b[i] - a[i]) * k).toString(16)).slice(-2); }).join('');
  };
  S.font = function (px, bold) { return (bold ? '600 ' : '') + Math.max(11, px) + 'px "Source Sans 3", -apple-system, "Segoe UI", system-ui, sans-serif'; };

  /* ---------- drawing helpers ---------- */
  S.rr = function (ctx, x, y, w, h, r) {
    r = Math.min(r, Math.abs(w) / 2, Math.abs(h) / 2);
    ctx.beginPath();
    ctx.moveTo(x + r, y); ctx.lineTo(x + w - r, y); ctx.arcTo(x + w, y, x + w, y + r, r);
    ctx.lineTo(x + w, y + h - r); ctx.arcTo(x + w, y + h, x + w - r, y + h, r);
    ctx.lineTo(x + r, y + h); ctx.arcTo(x, y + h, x, y + h - r, r);
    ctx.lineTo(x, y + r); ctx.arcTo(x, y, x + r, y, r); ctx.closePath();
  };
  S.text = function (ctx, str, x, y, o) {
    o = o || {};
    ctx.font = S.font(o.size || 12, o.bold);
    ctx.fillStyle = o.col || S.t().mut;
    ctx.textAlign = o.align || 'left';
    ctx.textBaseline = o.base || 'middle';
    ctx.fillText(str, x, y);
  };
  S.path = function (ctx, pts, col, lw, dash) {
    if (pts.length < 2) return;
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (var i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
    ctx.strokeStyle = col; ctx.lineWidth = lw || 2; ctx.lineJoin = 'round'; ctx.lineCap = 'round';
    ctx.setLineDash(dash || []); ctx.stroke(); ctx.setLineDash([]);
  };
  S.dot = function (ctx, x, y, r, col, ring) {
    ctx.beginPath(); ctx.arc(x, y, r, 0, 6.2832); ctx.fillStyle = col; ctx.fill();
    if (ring) { ctx.strokeStyle = ring; ctx.lineWidth = 2; ctx.stroke(); }
  };
  S.ticks = function (a, b, n) {
    var span = b - a, raw = span / (n || 5), p = Math.pow(10, Math.floor(Math.log10(raw))), m = raw / p;
    var step = (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p, out = [];
    for (var v = Math.ceil(a / step - 1e-9) * step; v <= b + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
    return out;
  };
  /* Axes for a plot box b = {x, y, w, h}. Returns scale functions X and Y. */
  S.axes = function (ctx, b, o) {
    var t = S.t();
    var fx = o.logx ? Math.log10 : function (v) { return v; };
    var fy = o.logy ? Math.log10 : function (v) { return v; };
    var X = function (v) { return b.x + (fx(v) - fx(o.x0)) / (fx(o.x1) - fx(o.x0)) * b.w; };
    var Y = function (v) { return b.y + b.h - (fy(v) - fy(o.y0)) / (fy(o.y1) - fy(o.y0)) * b.h; };
    var pw = function (lo, hi) { var r = []; for (var e = Math.ceil(Math.log10(lo) - 1e-9); e <= Math.log10(hi) + 1e-9; e++) r.push(Math.pow(10, e)); return r; };
    var xt = o.xt || (o.logx ? pw(o.x0, o.x1) : S.ticks(o.x0, o.x1, o.nx || 6));
    var yt = o.yt || (o.logy ? pw(o.y0, o.y1) : S.ticks(o.y0, o.y1, o.ny || 5));
    var xf = o.xf || S.fmt, yf = o.yf || S.fmt;
    ctx.lineWidth = 1; ctx.strokeStyle = t.line;
    yt.forEach(function (v) {
      var y = Math.round(Y(v)) + 0.5;
      ctx.beginPath(); ctx.moveTo(b.x, y); ctx.lineTo(b.x + b.w, y); ctx.stroke();
      S.text(ctx, yf(v), b.x - 7, y, { align: 'right', size: 11 });
    });
    xt.forEach(function (v) {
      var x = Math.round(X(v)) + 0.5;
      if (o.xgrid) { ctx.beginPath(); ctx.moveTo(x, b.y); ctx.lineTo(x, b.y + b.h); ctx.stroke(); }
      S.text(ctx, xf(v), x, b.y + b.h + 13, { align: 'center', size: 11 });
    });
    ctx.strokeStyle = t.mut; ctx.beginPath(); ctx.moveTo(b.x, b.y + b.h + 0.5); ctx.lineTo(b.x + b.w, b.y + b.h + 0.5); ctx.stroke();
    if (o.xl) S.text(ctx, o.xl, b.x + b.w / 2, b.y + b.h + 32, { align: 'center', size: 12 });
    if (o.yl) S.text(ctx, o.yl, b.x - 4, b.y - 13, { align: 'left', size: 12 });
    return { X: X, Y: Y };
  };
  /* Tooltip drawn on the canvas near (x, y). lines: first is bold. */
  S.tip = function (ctx, W, H, x, y, lines) {
    var t = S.t(), w = 0, i;
    for (i = 0; i < lines.length; i++) { ctx.font = S.font(12, i === 0); w = Math.max(w, ctx.measureText(lines[i]).width); }
    w += 18; var h = lines.length * 17 + 11;
    var bx = S.clamp(x + 12, 4, W - w - 4), by = S.clamp(y - h - 10, 4, H - h - 4);
    S.rr(ctx, bx, by, w, h, 3); ctx.fillStyle = t.ink; ctx.fill();
    for (i = 0; i < lines.length; i++) S.text(ctx, lines[i], bx + 9, by + 14 + i * 17, { col: t.bg, size: 12, bold: i === 0 });
  };
  /* Horizontal bar list with hover. rows: [{label, v, col, note}]. Returns nothing; draws value labels. */
  S.hbars = function (ctx, W, H, L, rows, o) {
    o = o || {};
    var t = S.t(), left = o.left || 150, right = o.right || 70, top = o.top || 8;
    var rh = Math.min(34, (H - top - (o.bottom || 8)) / rows.length), bw = W - left - right;
    var max = o.max || Math.max.apply(null, rows.map(function (r) { return r.v; }));
    var sc = o.log ? function (v) { return (Math.log10(v) - Math.log10(o.min)) / (Math.log10(max) - Math.log10(o.min)); } : function (v) { return v / max; };
    var hit = null;
    L.spots = rows.map(function (r, i) { return [left, top + (i + 0.5) * rh]; });
    rows.forEach(function (r, i) {
      var y = top + i * rh, bh = Math.min(20, rh - 8), by = y + (rh - bh) / 2, len = Math.max(2, sc(r.v) * bw);
      var over = L.mouse && L.mouse.y >= y && L.mouse.y < y + rh;
      if (over) { hit = r; ctx.fillStyle = S.rgba(t.ink, 0.05); ctx.fillRect(0, y, W, rh); }
      S.text(ctx, r.label, left - 10, y + rh / 2, { align: 'right', size: 12.5, col: t.ink, bold: !!r.hi });
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(left, by, len, bh, [0, 4, 4, 0]); else ctx.rect(left, by, len, bh);
      ctx.fillStyle = r.col || t.c[0]; ctx.fill();
      S.text(ctx, r.val || S.fmt(r.v), left + len + 7, y + rh / 2, { size: 12, col: t.ink });
    });
    if (hit && hit.note) S.tip(ctx, W, H, L.mouse.x, L.mouse.y, [hit.label].concat(hit.note));
  };

  /* ---------- labs ---------- */
  var labs = [];
  var raf = window.requestAnimationFrame ? window.requestAnimationFrame.bind(window) : function (f) { return setTimeout(f, 16); };
  var still = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);

  S.lab = function (id, o) {
    var root = document.getElementById(id);
    if (!root) return null;
    o = o || {};
    root.className = 'lab';
    root.innerHTML = '';
    root.setAttribute('role', 'figure');
    root.setAttribute('aria-label', o.title || 'Interactive figure');
    var head = S.el('div', 'lab-head', '<span class="lab-tag' + (o.sim ? ' sim' : '') + '">' + (o.sim ? 'Simulated' : (o.tag || 'Interactive')) + '</span><p class="lab-title">' + (o.title || '') + '</p>');
    var L = { root: root, s: {}, h: o.height || 340, t: 0, dt: 0, playing: false, visible: true };
    /* Reading L.mouse while drawing marks the figure as one that can be inspected, by pointer or by keyboard. */
    var mouse = null;
    Object.defineProperty(L, 'mouse', { get: function () { L.inspects = true; return mouse; }, set: function (m) { mouse = m; } });
    L.ctl = S.el('div', 'lab-ctl');
    L.stage = S.el('div', 'lab-stage');
    L.outEl = S.el('div', 'lab-out');
    L.outEl.setAttribute('aria-live', 'polite');
    root.appendChild(head); root.appendChild(L.ctl); root.appendChild(L.stage); root.appendChild(L.outEl);
    if (o.caption) root.appendChild(S.el('p', 'lab-cap', o.caption));
    if (o.canvas !== false) {
      L.cv = S.el('canvas');
      L.cv.setAttribute('role', 'img');
      L.cv.setAttribute('aria-label', o.title || 'Interactive figure');
      if (o.min) { L.cv.style.minWidth = o.min + 'px'; L.stage.classList.add('scroll'); }
      L.stage.appendChild(L.cv);
      L.ctx = L.cv.getContext && L.cv.getContext('2d');
      var point = function (e) {
        var r = L.cv.getBoundingClientRect();
        L.mouse = { x: e.clientX - r.left, y: e.clientY - r.top };
        L.redraw();
      };
      var clear = function () { L.mouse = null; L.redraw(); };
      L.cv.addEventListener('pointermove', point);
      L.cv.addEventListener('pointerdown', point);
      /* after a tap the detail stays until the next tap */
      L.cv.addEventListener('pointerleave', function (e) { if (e.pointerType !== 'touch') clear(); });
      L.cv.addEventListener('blur', clear);
      L.cv.addEventListener('keydown', function (e) {
        var d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
        if (e.key === 'Escape') clear();
        if (e.key === 'Enter') { L.render(); L.cv.click(); } /* draw first, so the click sees the latest item */
        if (!d) return;
        e.preventDefault();
        if (L.turn) L.turn(d[0], d[1]);
        else if (L.spots && L.spots.length) {
          /* Discrete items: go straight to the next one, however small it is. */
          var at = -1, near = 1e9;
          if (mouse) L.spots.forEach(function (p, i) { var q = Math.hypot(p[0] - mouse.x, p[1] - mouse.y); if (q < near) { near = q; at = i; } });
          var cols = L.spotCols || 1, to = at < 0 ? 0 : at + d[0] + d[1] * cols;
          if (to < 0 || to >= L.spots.length) to = at;
          L.mouse = { x: L.spots[to][0], y: L.spots[to][1] };
        } else {
          var m = mouse || { x: L.W / 2, y: L.H / 2 };
          L.mouse = { x: S.clamp(m.x + d[0] * 10, 0, L.W - 1), y: S.clamp(m.y + d[1] * 10, 0, L.H - 1) };
        }
        /* figures wider than a phone scroll sideways: keep the selection centered in view */
        if (!L.turn) L.stage.scrollLeft = L.mouse.x - L.stage.clientWidth / 2;
        L.redraw();
      });
    }
    var pending = false;
    L.redraw = function () { if (pending) return; pending = true; raf(function () { pending = false; L.render(); }); };
    L.render = function () {
      if (L.update) L.update(L.s);
      if (!L.cv || !L.ctx || !L.draw) return;
      var w = Math.max(o.min || 260, Math.floor(L.stage.clientWidth || 720));
      var h = Math.round(w < 520 ? Math.max(240, L.h * 0.82) : L.h);
      var d = Math.min(2, window.devicePixelRatio || 1);
      if (L.cv.width !== Math.round(w * d) || L.cv.height !== Math.round(h * d)) {
        L.cv.width = Math.round(w * d); L.cv.height = Math.round(h * d); L.cv.style.height = h + 'px';
      }
      L.ctx.setTransform(d, 0, 0, d, 0, 0);
      L.ctx.clearRect(0, 0, w, h);
      L.W = w; L.H = h;
      L.draw(L.ctx, w, h, L.s);
      if ((L.inspects || L.turn) && L.cv.tabIndex < 0) {
        L.cv.tabIndex = 0;
        L.cv.setAttribute('aria-label', (o.title || 'Interactive figure') + '. Arrow keys ' + (L.turn ? 'rotate the scene.' : L.spots ? 'move between items.' : 'move the inspection point.'));
      }
    };
    L.out = function (html) { if (L.outEl.innerHTML !== html) L.outEl.innerHTML = html; };
    L.kv = function (pairs, verdict) { // [[value, label], ...]
      L.out('<div class="kv">' + pairs.map(function (p) { return '<div><b>' + p[0] + '</b><span>' + p[1] + '</span></div>'; }).join('') + '</div>' + (verdict ? '<div class="verdict">' + verdict + '</div>' : ''));
    };
    L.slider = function (key, label, min, max, step, val, fmt) {
      fmt = fmt || function (v) { return S.num(v); };
      var wrap = S.el('label', 'ctl', '<span class="ctl-l">' + label + '</span>');
      var inp = S.el('input'); inp.type = 'range'; inp.min = min; inp.max = max; inp.step = step; inp.value = val;
      var out = S.el('output'); out.textContent = fmt(val);
      wrap.appendChild(inp); wrap.appendChild(out); L.ctl.appendChild(wrap);
      L.s[key] = val;
      inp.addEventListener('input', function () { L.s[key] = +inp.value; out.textContent = fmt(L.s[key]); if (L.onchange) L.onchange(key); L.redraw(); });
      (L.set = L.set || {})[key] = function (v) { L.s[key] = v; inp.value = v; out.textContent = fmt(v); };
      return L;
    };
    L.seg = function (key, label, opts, val) { // opts: [[value, text], ...]
      var wrap = S.el('div', 'ctl', label ? '<span class="ctl-l">' + label + '</span>' : '');
      var seg = S.el('div', 'seg'); seg.setAttribute('role', 'group'); if (label) seg.setAttribute('aria-label', label);
      var btns = opts.map(function (op) {
        var b = S.el('button', '', op[1]); b.type = 'button';
        b.addEventListener('click', function () { pick(op[0]); if (L.onchange) L.onchange(key); L.redraw(); });
        seg.appendChild(b); return b;
      });
      function pick(v) { L.s[key] = v; btns.forEach(function (b, i) { b.setAttribute('aria-pressed', String(opts[i][0] === v)); }); }
      pick(val); wrap.appendChild(seg); L.ctl.appendChild(wrap);
      (L.set = L.set || {})[key] = pick;
      return L;
    };
    L.toggle = function (key, label, val) {
      var wrap = S.el('label', 'ctl');
      var inp = S.el('input'); inp.type = 'checkbox'; inp.checked = !!val;
      wrap.appendChild(inp); wrap.appendChild(S.el('span', '', label)); L.ctl.appendChild(wrap);
      L.s[key] = !!val;
      inp.addEventListener('change', function () { L.s[key] = inp.checked; if (L.onchange) L.onchange(key); L.redraw(); });
      (L.set = L.set || {})[key] = function (v) { L.s[key] = !!v; inp.checked = !!v; };
      return L;
    };
    L.button = function (label, fn, cls) {
      var b = S.el('button', 'btn' + (cls ? ' ' + cls : ''), label); b.type = 'button';
      b.addEventListener('click', function () { fn(L); L.redraw(); });
      L.ctl.appendChild(b); return L;
    };
    /* Adds Play and Reset. Nothing moves until Play is pressed. With reduced motion, Play becomes Step. */
    L.animate = function (label) {
      var play = S.el('button', 'btn play', still ? 'Step' : label), reset = S.el('button', 'btn', 'Reset');
      play.type = reset.type = 'button';
      L.ctl.appendChild(play); L.ctl.appendChild(reset);
      var set = function (on) { L.playing = on; L.dt = 0; if (!still) play.textContent = on ? 'Pause' : label; L.outEl.setAttribute('aria-live', on ? 'off' : 'polite'); };
      L.reset = function () { set(false); L.t = 0; if (L.home) L.home(); };
      play.addEventListener('click', function () {
        if (still) { L.dt = 0.5; L.t += 0.5; L.render(); L.dt = 0; } else set(!L.playing);
      });
      reset.addEventListener('click', function () { L.reset(); L.redraw(); });
      if (still) return L;
      if (window.IntersectionObserver) {
        L.visible = false;
        new IntersectionObserver(function (en) { L.visible = en[0].isIntersecting; }, { rootMargin: '80px' }).observe(root);
      }
      var prev = 0;
      var loop = function (ts) {
        if (L.playing && L.visible && !document.hidden) { L.dt = Math.min(0.05, (ts - prev) / 1000); L.t += L.dt; L.render(); L.dt = 0; }
        prev = ts; raf(loop);
      };
      raf(loop);
      return L;
    };
    if (window.ResizeObserver) new ResizeObserver(function () { L.redraw(); }).observe(L.stage);
    labs.push(L);
    raf(function () { L.render(); });
    return L;
  };
  S.redrawAll = function () { theme = null; labs.forEach(function (L) { L.redraw(); }); };
  S.labs = labs;
  window.addEventListener('resize', function () { labs.forEach(function (L) { L.redraw(); }); });
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(S.redrawAll);

  /* ---------- 3D scene: orbit camera, painter's-algorithm depth sort ---------- */
  S.scene = function (L, o) {
    o = o || {};
    var sc = { yaw: o.yaw == null ? 0.7 : o.yaw, pitch: o.pitch == null ? 0.42 : o.pitch, dist: o.dist || 8, zoom: o.zoom || 1, spin: o.spin == null ? 0.0025 : o.spin, items: [] };
    var home = [sc.yaw, sc.pitch];
    L.home = function () { sc.yaw = home[0]; sc.pitch = home[1]; };
    L.turn = function (dx, dy) { sc.yaw += dx * 0.12; sc.pitch = S.clamp(sc.pitch + dy * 0.1, -1.35, 1.35); };
    var cy, sy, cp, sp, w, h, f, drag = null;
    var cv = L.cv;
    if (cv) {
      cv.classList.add('grab');
      cv.addEventListener('pointerdown', function (e) { drag = { x: e.clientX, y: e.clientY }; if (cv.setPointerCapture) { try { cv.setPointerCapture(e.pointerId); } catch (err) { /* synthetic event */ } } });
      cv.addEventListener('pointermove', function (e) {
        if (!drag) return;
        sc.yaw += (e.clientX - drag.x) * 0.009;
        sc.pitch = S.clamp(sc.pitch + (e.clientY - drag.y) * 0.007, -1.35, 1.35);
        drag = { x: e.clientX, y: e.clientY }; L.redraw();
      });
      var up = function () { drag = null; };
      cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up);
    }
    sc.begin = function (W, H) {
      if (L.dt && !drag) sc.yaw += sc.spin * 60 * L.dt;
      w = W; h = H; sc.items.length = 0;
      cy = Math.cos(sc.yaw); sy = Math.sin(sc.yaw); cp = Math.cos(sc.pitch); sp = Math.sin(sc.pitch);
      f = Math.min(w, h * 1.25) * sc.zoom;
    };
    function rot(p) { // world to camera orientation
      var x = p[0] * cy - p[2] * sy, z = p[0] * sy + p[2] * cy;
      return [x, p[1] * cp + z * sp, -p[1] * sp + z * cp];
    }
    sc.P = function (p) { // world point to [screenX, screenY, depth]
      var r = rot(p), zc = Math.max(0.2, r[2] + sc.dist), k = f / zc;
      return [w / 2 + r[0] * k, h / 2 - r[1] * k + (o.dy || 0), zc];
    };
    sc.quad = function (pts, fill, stroke, lw, bias) {
      var q = pts.map(sc.P), z = 0;
      q.forEach(function (p) { z += p[2]; });
      sc.items.push({ z: z / q.length + (bias || 0), f: function (ctx) {
        ctx.beginPath(); ctx.moveTo(q[0][0], q[0][1]);
        for (var i = 1; i < q.length; i++) ctx.lineTo(q[i][0], q[i][1]);
        ctx.closePath();
        if (fill) { ctx.fillStyle = fill; ctx.fill(); }
        if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw || 1; ctx.lineJoin = 'round'; ctx.stroke(); }
      } });
    };
    sc.line = function (a, b, col, lw, dash, bias) {
      var A = sc.P(a), B = sc.P(b);
      sc.items.push({ z: (A[2] + B[2]) / 2 + (bias || 0), f: function (ctx) {
        ctx.beginPath(); ctx.moveTo(A[0], A[1]); ctx.lineTo(B[0], B[1]);
        ctx.strokeStyle = col; ctx.lineWidth = lw || 1.5; ctx.lineCap = 'round'; ctx.setLineDash(dash || []); ctx.stroke(); ctx.setLineDash([]);
      } });
    };
    sc.path = function (pts, col, lw, bias) { for (var i = 1; i < pts.length; i++) sc.line(pts[i - 1], pts[i], col, lw, null, bias); };
    sc.dot = function (p, r, col, ring, bias) {
      var A = sc.P(p);
      sc.items.push({ z: A[2] + (bias || 0), f: function (ctx) { S.dot(ctx, A[0], A[1], r, col, ring); } });
    };
    sc.text = function (p, str, opt) {
      var A = sc.P(p);
      sc.items.push({ z: -1e9, f: function (ctx) { S.text(ctx, str, A[0] + ((opt && opt.dx) || 0), A[1] + ((opt && opt.dy) || 0), opt); } });
    };
    var FACES = [ // normal, then four corner sign triples
      [[1, 0, 0], [[1, -1, -1], [1, 1, -1], [1, 1, 1], [1, -1, 1]]],
      [[-1, 0, 0], [[-1, -1, -1], [-1, -1, 1], [-1, 1, 1], [-1, 1, -1]]],
      [[0, 1, 0], [[-1, 1, -1], [-1, 1, 1], [1, 1, 1], [1, 1, -1]]],
      [[0, -1, 0], [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1]]],
      [[0, 0, 1], [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]],
      [[0, 0, -1], [[-1, -1, -1], [-1, 1, -1], [1, 1, -1], [1, -1, -1]]]
    ];
    var LIGHT = [0.35, 0.85, -0.4];
    /* Box centred at c with full size sz. opt: {alpha, stroke, wire} */
    sc.box = function (c, sz, col, opt) {
      opt = opt || {};
      var t = S.t();
      FACES.forEach(function (F) {
        var n = F[0], pts = F[1].map(function (s) { return [c[0] + s[0] * sz[0] / 2, c[1] + s[1] * sz[1] / 2, c[2] + s[2] * sz[2] / 2]; });
        if (opt.wire) { sc.quad(pts, null, col, opt.lw || 1, 0.001); return; }
        var ctr = [c[0] + n[0] * sz[0] / 2, c[1] + n[1] * sz[1] / 2, c[2] + n[2] * sz[2] / 2];
        var rc = rot(ctr), rn = rot(n);
        if (opt.alpha == null && rn[0] * rc[0] + rn[1] * rc[1] + rn[2] * (rc[2] + sc.dist) > 0) return; // back face
        var k = 0.55 + 0.45 * Math.max(0, n[0] * LIGHT[0] + n[1] * LIGHT[1] + n[2] * LIGHT[2]);
        var shade = S.mix(col, '#000000', (1 - k) * 0.75);
        sc.quad(pts, opt.alpha != null ? S.rgba(shade, opt.alpha) : shade, opt.stroke === false ? null : (opt.stroke || S.rgba(t.panel, 0.55)), 1);
      });
    };
    sc.flush = function (ctx) {
      sc.items.sort(function (a, b) { return b.z - a.z; });
      for (var i = 0; i < sc.items.length; i++) sc.items[i].f(ctx);
    };
    sc.hint = function (ctx) { S.text(ctx, 'drag or use arrow keys to rotate', w - 10, h - 12, { align: 'right', size: 11 }); };
    return sc;
  };

  /* ---------- page layout ----------
     Groups the flat blocks of <main> so wide screens can put text beside the figure it introduces.
     Runs before the chapter script, while figures are still empty <div id> placeholders. */
  function arrange() {
    var main = document.querySelector('main');
    if (!main) return;
    var buf = [], row = null;
    var wrap = function (cls, els) { var d = S.el('div', cls); els.forEach(function (e) { d.appendChild(e); }); return d; };
    /* Text left over: comment on the figure above if there is one, otherwise a plain text block. */
    var flush = function () {
      if (!buf.length) { row = null; return; }
      if (row) row.appendChild(wrap('after', buf)); else main.appendChild(wrap('flow-text', buf));
      buf = []; row = null;
    };
    Array.prototype.slice.call(main.children).forEach(function (e) {
      if (e.tagName === 'H2' || (e.tagName === 'H3' && row)) flush();
      if (e.tagName === 'DIV' && e.id && !e.children.length) {
        var fig = e, text = buf; buf = [];
        row = S.el('div', 'row');
        row.appendChild(wrap('txt', text)); row.appendChild(fig); main.appendChild(row);
      } else if (e.tagName === 'SECTION' || e.tagName === 'TABLE' || /\b(tiles|cards|scroll|two)\b/.test(e.className)) {
        flush(); main.appendChild(e.tagName === 'TABLE' ? wrap('scroll', [e]) : e);
      } else buf.push(e);
    });
    flush();
  }
  arrange();

  /* ---------- page chrome ---------- */
  function chrome() {
    var n = +(document.body.getAttribute('data-ch') || 0), ch = S.chapters;
    var hero = document.querySelector('.hero');
    if (hero) {
      var words = document.querySelector('main').textContent.split(/\s+/).length, figs = labs.length;
      hero.appendChild(S.el('p', 'meta', n ? document.querySelectorAll('main h2').length + ' sections, ' + figs + ' figures · about ' + Math.max(2, Math.round(words / 200)) + ' minutes'
        : '10 chapters, 48 figures · read in any order'));
    }
    var top = document.getElementById('top');
    if (top) {
      top.className = 'top';
      top.innerHTML = '<div class="top-in"><a class="home" href="../">Visual Learn</a><a class="brand" href="index.html">Smol Training Playbook</a>' +
        '<span class="crumb">' + (n ? 'Chapter ' + n + ' of ' + (ch.length - 1) + ' · ' + ch[n][1] : 'Overview') + '</span>' +
        '<details class="menu"><summary>Chapters</summary><ol>' + ch.map(function (c, i) {
          return '<li><a href="' + c[0] + '"' + (i === n ? ' aria-current="page"' : '') + '><b>' + (i || '·') + '</b>' + c[1] + '</a></li>';
        }).join('') + '</ol></details></div><div class="bar" id="bar"></div>';
      var bar = document.getElementById('bar');
      var onScroll = function () {
        var d = document.documentElement, max = d.scrollHeight - window.innerHeight;
        bar.style.width = (max > 0 ? S.clamp(window.scrollY / max, 0, 1) * 100 : 0) + '%';
      };
      window.addEventListener('scroll', onScroll, { passive: true }); onScroll();
      document.addEventListener('click', function (e) { var m = top.querySelector('.menu'); if (m.open && !m.contains(e.target)) m.open = false; });
    }
    var foot = document.getElementById('foot');
    if (foot) {
      foot.className = 'foot';
      var prev = n > 0 ? ch[n - 1] : null, next = n < ch.length - 1 ? ch[n + 1] : null;
      foot.innerHTML = '<nav class="pn" aria-label="Chapters">' +
        (prev ? '<a href="' + prev[0] + '"><small>← Previous</small>' + prev[1] + '</a>' : '') +
        (next ? '<a class="next" href="' + next[0] + '"><small>Next →</small>' + next[1] + '</a>' : '') + '</nav>' +
        '<p class="src">An independent explainer of <a href="' + S.source + '"><cite>The Smol Training Playbook</cite></a> by the Hugging Face team (2025), read in December 2026. Numbers and findings come from the playbook. Figures tagged “Simulated” are toy models built to show a mechanism; they are not the playbook’s measurements. Part of <a href="../">Visual Learn</a>. <a href="https://github.com/sghael/visual-learn/tree/main/smol-training-playbook">Source and tests</a>.</p>';
    }
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', chrome); else chrome();
})();
