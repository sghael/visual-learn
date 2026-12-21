/* Chapter 4: RoPE dials, 3D helix, relative offsets, base frequency, RNoPE stack, attention scope. */
(function () {
  'use strict';
  var BASES = [[1e4, '10k'], [5e4, '50k'], [2e6, '2M']];
  function arrow(ctx, cx, cy, r, a, col, lw) {
    var x = cx + Math.cos(a) * r, y = cy - Math.sin(a) * r;
    S.path(ctx, [[cx, cy], [x, y]], col, lw || 2.5);
    S.dot(ctx, x, y, (lw || 2.5) + 1.5, col);
  }
  function ring(ctx, cx, cy, r, col) { ctx.beginPath(); ctx.arc(cx, cy, r, 0, 6.2832); ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.stroke(); }

  /* ---- dials ---- */
  (function () {
    var L = S.lab('dials', { title: 'Eight of the 32 dials in one attention head', height: 290, caption: 'Each dial is one pair of numbers in a 64-number query or key vector. Move the token along the sequence and watch how far each pair turns. The gray hand marks position 0.' });
    if (!L) return;
    L.slider('p', 'Token position', 0, 60, 1, 3, function (v) { return v; }).seg('b', 'Base', BASES, 1e4);
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), ks = [0, 4, 8, 12, 16, 20, 24, 28], cols = w < 560 ? 4 : 8, rows = 8 / cols;
      var cw = (w - 20) / cols, ch = (h - 10) / rows, r = Math.min(cw * 0.36, ch * 0.3);
      ks.forEach(function (k, i) {
        var cx = 10 + cw * (i % cols + 0.5), cy = 8 + ch * (Math.floor(i / cols) + 0.44), th = s.p * Math.pow(s.b, -k / 32);
        ring(ctx, cx, cy, r, t.line);
        arrow(ctx, cx, cy, r, 0, S.rgba(t.mut, 0.5), 1.5);
        if (th > 0.02) { ctx.beginPath(); ctx.moveTo(cx, cy); ctx.arc(cx, cy, r * 0.55, 0, -Math.min(th, 6.2832), true); ctx.closePath(); ctx.fillStyle = S.rgba(t.c[0], 0.16); ctx.fill(); }
        arrow(ctx, cx, cy, r, th, t.c[0]);
        S.text(ctx, 'pair ' + k, cx, cy + r + 16, { align: 'center', col: t.ink, size: 12, bold: true });
        var deg = th * 180 / Math.PI;
        S.text(ctx, deg >= 360 ? S.num(th / 6.2832, 1) + ' turns' : S.num(deg, deg < 10 ? 1 : 0) + '°', cx, cy + r + 32, { align: 'center', size: 11.5 });
      });
      var a0 = s.p;
      L.kv([[S.num(a0, 0) + ' rad', 'pair 0 angle (' + S.num(a0 * 180 / Math.PI, 0) + '°)'], [S.num(s.p * Math.pow(s.b, -28 / 32) * 180 / Math.PI, 2) + '°', 'pair 28 angle']],
        s.p === 3 ? 'Position 3 is the playbook\'s example: "fox" in "The quick brown fox" turns pair 0 by 3 radians, about 172°, whatever the base.' : 'Raising the base slows every pair except pair 0.');
    };
  })();

  /* ---- 3D helix ---- */
  (function () {
    var L = S.lab('helix', { title: 'One pair, followed along the sequence', tag: 'Interactive · 3D', height: 360, caption: 'The long axis is token position (0 to 48). The curve is where one pair of numbers points at each position. Dots mark whole tokens; the highlighted spoke is the position you choose.' });
    if (!L) return;
    L.slider('k', 'Pair', 0, 31, 1, 6, function (v) { return v; }).slider('p', 'Token position', 0, 48, 1, 12, function (v) { return v; }).seg('b', 'Base', BASES, 1e4);
    var sc = S.scene(L, { yaw: -0.5, pitch: 0.3, dist: 8.5, spin: 0.003 });
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), N = 48, th = Math.pow(s.b, -s.k / 32), i, pts = [];
      var PX = function (p) { return -3.1 + 6.2 * p / N; };
      sc.begin(w, h);
      sc.line([PX(0), 0, 0], [PX(N), 0, 0], t.mut, 1.2);
      [0, N].forEach(function (p) { var c = []; for (i = 0; i <= 40; i++) c.push([PX(p), Math.cos(i / 40 * 6.2832), Math.sin(i / 40 * 6.2832)]); sc.path(c, S.rgba(t.mut, 0.45), 1); });
      var steps = Math.min(1400, Math.max(200, Math.ceil(N * th * 14)));
      for (i = 0; i <= steps; i++) { var p = i / steps * N; pts.push([PX(p), Math.cos(p * th), Math.sin(p * th)]); }
      sc.path(pts, t.c[0], 2);
      for (i = 0; i <= N; i++) sc.dot([PX(i), Math.cos(i * th), Math.sin(i * th)], i === s.p ? 6 : 2.6, i === s.p ? t.c[1] : t.c[0], i === s.p ? t.panel : null);
      sc.line([PX(s.p), 0, 0], [PX(s.p), Math.cos(s.p * th), Math.sin(s.p * th)], t.c[1], 2.5);
      sc.text([PX(0), -1.25, 0], 'position 0', { align: 'center', size: 11.5 });
      sc.text([PX(N), -1.25, 0], 'position 48', { align: 'center', size: 11.5 });
      sc.flush(ctx); sc.hint(ctx);
      L.kv([[S.num(th, th < 0.01 ? 4 : 3) + ' rad', 'turn per token'], [th > 1e-9 ? S.fmt(6.2832 / th, 1) : '∞', 'tokens per full turn'], [S.num(s.p * th / 6.2832, 2), 'turns at position ' + s.p]],
        6.2832 / th > 96 ? 'This pair barely moves over 48 tokens. It is useless for telling neighbors apart and useful for telling far-apart tokens apart.' : (th > 0.6 ? 'This pair spins so fast that it repeats every few tokens. It separates neighbors well and says nothing about long distances.' : null));
    };
    L.animate('Rotate');
  })();

  /* ---- relative offset ---- */
  (function () {
    var L = S.lab('rel', { title: 'Only the distance between two tokens matters', height: 300, caption: 'The orange hand is a key at one position, the blue hand a query some tokens later, for a single pair. "Slide both" moves the two tokens along the sequence together.' });
    if (!L) return;
    L.slider('g', 'Distance between tokens', 0, 16, 1, 5, function (v) { return v; }).slider('n', 'Slide both along the sequence', 0, 40, 1, 0, function (v) { return '+' + v; }).seg('k', 'Pair', [[4, '4'], [8, '8'], [12, '12']], 8);
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), th = Math.pow(1e4, -s.k / 32), r = Math.min(h * 0.33, w * 0.2), cx = w < 560 ? w / 2 : w * 0.3, cy = h * 0.42;
      var ak = s.n * th, aq = (s.n + s.g) * th;
      ring(ctx, cx, cy, r, t.line);
      if (s.g > 0) { ctx.beginPath(); ctx.moveTo(cx, cy); ctx.arc(cx, cy, r * 0.62, -ak, -aq, true); ctx.closePath(); ctx.fillStyle = S.rgba(t.c[2], 0.3); ctx.fill(); }
      arrow(ctx, cx, cy, r, ak, t.c[1]); arrow(ctx, cx, cy, r, aq, t.c[0]);
      var N = 56, x0 = 20, bw = (w - 40) / (N + 1), y = h - 30, i;
      for (i = 0; i <= N; i++) { ctx.fillStyle = i === s.n ? t.c[1] : i === s.n + s.g ? t.c[0] : t.soft; S.rr(ctx, x0 + i * bw + 0.5, y, Math.max(2, bw - 1.5), 12, 2); ctx.fill(); }
      if (s.g === 0) { ctx.fillStyle = t.c[0]; S.rr(ctx, x0 + s.n * bw + 0.5, y, Math.max(2, bw - 1.5), 6, 2); ctx.fill(); }
      S.text(ctx, 'key at position ' + s.n + ', query at position ' + (s.n + s.g), x0, y - 12, { size: 12, col: t.ink });
      if (w >= 560) {
        var tx = w * 0.56;
        S.text(ctx, 'key angle      ' + S.num(ak * 180 / Math.PI, 0) + '°', tx, cy - 38, { size: 13, col: t.ink });
        S.text(ctx, 'query angle   ' + S.num(aq * 180 / Math.PI, 0) + '°', tx, cy - 14, { size: 13, col: t.ink });
        S.text(ctx, 'difference     ' + S.num(s.g * th * 180 / Math.PI, 0) + '°', tx, cy + 10, { size: 13, col: t.ink, bold: true });
        S.text(ctx, 'The green wedge never changes when you slide.', tx, cy + 38, { size: 12 });
      }
      L.kv([[S.num(s.g * th * 180 / Math.PI, 0) + '°', 'angle between them'], [S.num(Math.cos(s.g * th), 2), 'this pair\'s factor in the score, cos(distance × speed)']]);
    };
  })();

  /* ---- base frequency and distance ---- */
  (function () {
    var L = S.lab('decay', { title: 'How far can a head see? The effect of the base', tag: 'Computed from the formula', height: 330, caption: 'The curve is the average of cos(distance × speed) over all 32 pairs: how similar a vector looks to an identical copy of itself that many tokens away, lightly smoothed. It is the RoPE formula evaluated directly, not a measurement of a trained model.' });
    if (!L) return;
    L.slider('lb', 'Base', 4, 7, 0.1, 6.3, function (v) { return S.fmt(Math.pow(10, v), 1); });
    function f(base, dlt) {
      var a = 0, j, k, n = 0;
      for (j = -4; j <= 4; j++) { var d = dlt * Math.pow(2, j / 30); for (k = 0; k < 32; k++) { a += Math.cos(d * Math.pow(base, -k / 32)); n++; } }
      return a / n;
    }
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), b = { x: 44, y: 30, w: w - 64, h: h - 84 }, base = Math.pow(10, s.lb), i;
      var A = S.axes(ctx, b, { x0: 1, x1: 131072, y0: -0.2, y1: 1, logx: true, xt: [1, 8, 64, 512, 4096, 32768, 131072], xf: function (v) { return S.fmt(v, 0); }, yt: [0, 0.25, 0.5, 0.75, 1], yf: function (v) { return S.num(v, 2); }, xl: 'distance between two tokens', yl: 'similarity' });
      [4096, 65536].forEach(function (v) {
        S.path(ctx, [[A.X(v), b.y], [A.X(v), b.y + b.h]], t.mut, 1, [3, 4]);
        S.text(ctx, v === 4096 ? '4k training' : '64k target', A.X(v) - 5, b.y + 9, { size: 11, align: 'right' });
      });
      var series = [[1e4, t.c[1]], [base, t.c[0]]], vals = [];
      series.forEach(function (se, si) {
        var pts = [];
        for (i = 0; i <= 150; i++) { var d = Math.pow(131072, i / 150); pts.push([A.X(d), A.Y(f(se[0], d))]); }
        S.path(ctx, pts, se[1], si ? 2.5 : 2);
      });
      if (L.mouse && L.mouse.x >= b.x && L.mouse.x <= b.x + b.w) {
        var dm = Math.pow(131072, (L.mouse.x - b.x) / b.w);
        S.path(ctx, [[L.mouse.x, b.y], [L.mouse.x, b.y + b.h]], t.mut, 1);
        series.forEach(function (se) { var v = f(se[0], dm); vals.push(v); S.dot(ctx, L.mouse.x, A.Y(v), 4.5, se[1], t.panel); });
        S.tip(ctx, w, h, L.mouse.x, L.mouse.y, [S.comma(dm) + ' tokens apart', 'base 10k: ' + S.num(vals[0], 2), 'base ' + S.fmt(base, 1) + ': ' + S.num(vals[1], 2)]);
      }
      L.out('<div class="legend"><span><i style="background:var(--s2)"></i>base 10,000 (a common default)</span><span><i style="background:var(--s1)"></i>base ' + S.fmt(base, 1) + ' (your setting)</span></div>' +
        '<div class="kv" style="margin-top:8px"><div><b>' + S.num(f(1e4, 32768), 2) + '</b><span>similarity at 32k, base 10k</span></div><div><b>' + S.num(f(base, 32768), 2) + '</b><span>similarity at 32k, your base</span></div></div>');
    };
  })();

  /* ---- RNoPE stack ---- */
  (function () {
    var L = S.lab('rnope', { title: 'Mixing RoPE and NoPE layers', canvas: false, tag: 'Interactive · playbook ablation', caption: 'A 16-layer stack, input at the left. The playbook\'s NoPE variant removes the rotation from every fourth layer.' });
    if (!L) return;
    L.seg('m', 'Design', [['rope', 'RoPE everywhere'], ['rnope', 'RNoPE (SmolLM3)'], ['l4', 'Llama 4 style']], 'rnope');
    var box = S.el('div'); L.stage.appendChild(box);
    var T = {
      rope: 'Every layer rotates queries and keys. This is the 1B ablation baseline, and what Llama 3, Qwen and Gemma do.',
      rnope: 'Three RoPE layers, then one layer with no positional encoding. <span class="ok">In the 1B ablation this matched pure RoPE</span> on loss and on short-context benchmarks, alone and combined with intra-document masking. SmolLM3 adopted the combination.',
      l4: 'Same layout, plus a restriction: the RoPE layers only attend within 8,192-token chunks, while the NoPE layers see the whole context. The cache for three layers in four stays small.'
    };
    L.update = function (s) {
      if (box.getAttribute('data-m') === s.m) return;
      box.setAttribute('data-m', s.m);
      var h = '<div class="stack">', i;
      for (i = 1; i <= 16; i++) { var n = s.m !== 'rope' && i % 4 === 0; h += '<span' + (n ? ' class="nope"' : '') + ' title="Layer ' + i + '">' + (n ? 'N' : s.m === 'l4' ? 'R▫' : 'R') + '</span>'; }
      box.innerHTML = h + '</div><div class="legend"><span><i style="background:var(--s1)"></i>R: RoPE layer' + (s.m === 'l4' ? ' (▫ chunked attention)' : '') + '</span>' + (s.m === 'rope' ? '' : '<span><i style="background:var(--s2)"></i>N: no positional encoding</span>') + '</div><p style="margin-bottom:0">' + T[s.m] + '</p>';
    };
  })();

  /* ---- attention scope ---- */
  (function () {
    var L = S.lab('scope', { title: 'Four masks for 16 tokens, trained on windows of 8', height: 400, caption: 'Rows ask, columns are read. Gold cells are pairs further apart than anything the model saw in training. Purple cells are anchors, at any distance.' });
    if (!L) return;
    L.seg('m', 'Mask', [['full', 'Full causal'], ['chunk', 'Chunked'], ['win', 'Sliding window'], ['sink', 'Window + sinks']], 'full');
    var N = 16, T = {
      full: 'Every earlier token is visible, so the cache holds the whole sequence. FAR of the TOTAL visible pairs sit at distances never seen in training.',
      chunk: 'Two blocks of 8. No pair is further apart than training allowed, but token 9 cannot see token 8, its direct neighbor.',
      win: 'Each token sees the last 8. Local context is always intact and the cache never exceeds 8 tokens. Anything older is forgotten.',
      sink: 'The first 2 tokens stay visible to everyone as anchors, plus a window of 6. Same cache size as the plain window. FAR of the TOTAL visible pairs reach an anchor from beyond the trained distance.'
    };
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), cs = Math.floor(Math.min((h - 40) / N, (w - 40) / N)), gx = Math.round((w - cs * N) / 2), gy = 22, i, j, maxRow = 0, far = 0, seen = 0;
      L.spots = []; L.spotCols = N;
      for (i = 0; i < N; i++) {
        var row = 0;
        for (j = 0; j < N; j++) {
          var d = i - j, sinkCell = s.m === 'sink' && j < 2 && d >= 6;
          var ok = j <= i && (s.m === 'full' || (s.m === 'chunk' && (i >> 3) === (j >> 3)) || (s.m === 'win' && d < 8) || (s.m === 'sink' && (d < 6 || j < 2)));
          L.spots.push([gx + (j + 0.5) * cs, gy + (i + 0.5) * cs]);
          if (ok) { row++; seen++; if (d >= 8) far++; }
          ctx.fillStyle = !ok ? t.soft : sinkCell ? t.c[6] : d >= 8 ? t.c[3] : t.c[0];
          S.rr(ctx, gx + j * cs + 1, gy + i * cs + 1, cs - 2, cs - 2, 3); ctx.fill();
        }
        maxRow = Math.max(maxRow, row);
      }
      if (L.mouse) {
        var r = Math.floor((L.mouse.y - gy) / cs), c = Math.floor((L.mouse.x - gx) / cs);
        if (r >= 0 && r < N && c >= 0 && c < N) { ctx.strokeStyle = t.ink; ctx.lineWidth = 2; ctx.strokeRect(gx, gy + r * cs, cs * N, cs); S.tip(ctx, w, h, L.mouse.x, L.mouse.y, ['Token ' + r + ' asking', c > r ? 'Token ' + c + ' is in the future: never visible' : 'Token ' + c + ' is ' + (r - c) + ' back']); }
      }
      L.out('<div class="kv"><div><b>' + maxRow + '</b><span>most tokens any row must cache</span></div><div><b>' + far + '</b><span>of ' + seen + ' visible pairs beyond the trained distance</span></div></div><div class="verdict">' + T[s.m].replace('FAR', far).replace('TOTAL', seen) + '</div>' +
        '<div class="legend"><span><i style="background:var(--s1)"></i>visible, familiar distance</span><span><i style="background:var(--s4)"></i>visible, unfamiliar distance</span><span><i style="background:var(--s7)"></i>attention sink, any distance</span><span><i style="background:var(--soft);border:1px solid var(--line)"></i>blocked</span></div>');
    };
  })();
})();
