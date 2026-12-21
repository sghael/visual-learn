/* Chapter 6: 3D loss surface, LR sweep, schedules, batch-size noise, parameters vs tokens. */
(function () {
  'use strict';

  /* ---- 3D loss surface ---- */
  (function () {
    var L = S.lab('surface', { title: 'Three optimizers on a narrow valley', sim: true, tag: 'Interactive · 3D', height: 420, caption: 'A toy loss with two weights: steep across the valley, nearly flat along it. Real models have billions of weights, but the same mix of steep and flat directions. Height is compressed so the valley floor stays visible. Drag to rotate, or focus the figure and use the arrow keys.' });
    if (!L) return;
    L.slider('lr', 'Learning rate', -2, 2, 0.25, 0, function (v) { return S.num(Math.pow(2, v), 2) + '× base'; })
      .toggle('sgd', 'SGD', true).toggle('mom', 'Momentum', true).toggle('adam', 'Adam', true);
    var A = 0.08, B = 1.3, N = 40, U = 3, V = 1.6;
    var f = function (u, v) { return 0.5 * (A * u * u + B * v * v); };
    var fmax = f(U, V);
    var W = function (u, v) { var uu = S.clamp(u, -U, U), vv = S.clamp(v, -V, V); return [uu * 0.72, 1.7 * Math.pow(f(uu, vv) / fmax, 0.5) - 0.75, vv * 1.15]; };
    function run(kind, m) {
      var u = -2.75, v = 1.35, pts = [[u, v]], mu = 0, mv = 0, su = 0, sv = 0, i, gu, gv, out = false;
      for (i = 1; i <= N; i++) {
        gu = A * u; gv = B * v;
        if (kind === 'sgd') { u -= 0.5 * m * gu; v -= 0.5 * m * gv; }
        else if (kind === 'mom') { mu = 0.9 * mu + gu; mv = 0.9 * mv + gv; u -= 0.1 * m * mu; v -= 0.1 * m * mv; }
        else {
          mu = 0.9 * mu + 0.1 * gu; mv = 0.9 * mv + 0.1 * gv; su = 0.95 * su + 0.05 * gu * gu; sv = 0.95 * sv + 0.05 * gv * gv;
          var c1 = 1 - Math.pow(0.9, i), c2 = 1 - Math.pow(0.95, i);
          u -= 0.07 * m * (mu / c1) / (Math.sqrt(su / c2) + 1e-8); v -= 0.07 * m * (mv / c1) / (Math.sqrt(sv / c2) + 1e-8);
        }
        if (Math.abs(v) > 50 || Math.abs(u) > 50) out = true;
        pts.push([u, v]);
      }
      return { pts: pts, out: out, loss: f(u, v) };
    }
    var sc = S.scene(L, { yaw: -0.5, pitch: 0.62, dist: 7.2, spin: 0, dy: 10 });
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), i, j, G = 14, m = Math.pow(2, s.lr);
      sc.begin(w, h);
      for (i = 0; i < G; i++) for (j = 0; j < G; j++) {
        var u0 = -U + 2 * U * i / G, u1 = -U + 2 * U * (i + 1) / G, v0 = -V + 2 * V * j / G, v1 = -V + 2 * V * (j + 1) / G;
        var k = Math.pow(f((u0 + u1) / 2, (v0 + v1) / 2) / fmax, 0.5);
        sc.quad([W(u0, v0), W(u1, v0), W(u1, v1), W(u0, v1)], S.mix(t.soft, t.mut, 0.12 + 0.5 * k), S.rgba(t.panel, 0.7), 1);
      }
      sc.dot(W(0, 0), 5, t.ink, t.panel, -0.6);
      sc.text(W(0, 0), 'lowest loss', { dy: 16, align: 'center', size: 11.5, col: t.ink });
      var kinds = [['sgd', 'SGD', t.c[0]], ['mom', 'Momentum', t.c[1]], ['adam', 'Adam', t.c[2]]], rows = [];
      /* at rest the full paths are drawn; Play retraces them once */
      if (L.t * 16 >= N) L.reset();
      var step = L.t === 0 ? N : Math.floor(L.t * 16);
      kinds.forEach(function (kd) {
        var r = run(kd[0], m);
        rows.push([r.out ? 'diverged' : S.num(r.loss, r.loss < 0.01 ? 5 : 3), kd[1] + ' loss after ' + N + ' steps']);
        if (!s[kd[0]]) return;
        var pts = r.pts.slice(0, step + 1).map(function (p) { var q = W(p[0], p[1]); q[1] += 0.02; return q; });
        sc.path(pts, kd[2], 2.2, -0.5);
        sc.dot(pts[pts.length - 1], 5, kd[2], t.panel, -0.8);
      });
      sc.flush(ctx); sc.hint(ctx);
      var sg = run('sgd', m);
      L.out('<div class="legend"><span><i style="background:var(--s1)"></i>SGD</span><span><i style="background:var(--s2)"></i>SGD with momentum</span><span><i style="background:var(--s3)"></i>Adam</span></div>');
      L.kv(rows, sg.out ? '<span class="no">SGD has diverged.</span> The step is now larger than the steep walls allow, so each update lands higher on the opposite side.' : (m <= 0.5 ? '<span class="meh">Stable but slow.</span> SGD crawls along the flat floor because its step is tied to the size of the gradient, which is tiny there.' : /* SGD changes sides of the valley on every step once 0.5 * m * B > 1 */
        (0.5 * m * B > 1 ? 'SGD overshoots the valley floor on every step and bounces between the walls.' : 'SGD drops down the steep wall in a few steps, then creeps along the flat floor.') + ' Momentum builds up speed along the floor and overshoots. Adam scales each direction by its own steepness, so it moves at a similar pace in both.'));
    };
    L.animate('Play');
  })();

  /* ---- LR sweep ---- */
  (function () {
    var L = S.lab('lrsweep', { title: 'One model, four learning rates', sim: true, height: 320, caption: 'The four learning rates and their outcomes are from the playbook\'s 1B ablation. The playbook\'s own curves are not reproduced here, so the curve shapes are drawn to match its description and the loss values are not real.' });
    if (!L) return;
    var D = [['1e-4', 'Stable, but converges much more slowly', 0.55, 0], ['5e-4', 'Good convergence', 1.5, 0], ['5e-3', 'Comparable to 5e-4', 1.42, 0], ['5e-2', 'Diverges almost immediately and never recovers', 0, 1]];
    L.draw = function (ctx, w, h) {
      var t = S.t(), b = { x: 44, y: 30, w: w - 150, h: h - 84 }, r = S.rng(3);
      var A = S.axes(ctx, b, { x0: 0, x1: 45, y0: 2, y1: 8, xt: [0, 15, 30, 45], yt: [2, 4, 6, 8], xl: 'training tokens (billions)', yl: 'training loss (illustrative)' });
      var hv = -1, ends = [];
      D.forEach(function (d, i) {
        var pts = [], x, y;
        for (x = 0; x <= 45; x += 0.5) {
          if (d[3]) y = x < 1.5 ? 7.6 - x * 1.2 : 7.4 + 0.25 * Math.sin(x * 0.9) * Math.exp(-x / 30);
          else y = 2.45 + (i === 2 ? 0.04 : 0) + 5.2 * Math.exp(-Math.pow(x * d[2], 0.55) * 0.95) + (r() - 0.5) * 0.05;
          pts.push([A.X(x), A.Y(y)]);
        }
        ends.push(pts[pts.length - 1]);
        S.path(ctx, pts, t.c[i], 2.2);
      });
      var ly = [];
      ends.forEach(function (e, i) { var y = e[1]; ly.forEach(function (p) { if (Math.abs(p - y) < 14) y = p + 14; }); ly.push(y); S.dot(ctx, e[0], e[1], 3.5, t.c[i]); S.text(ctx, 'LR ' + D[i][0], e[0] + 9, y, { size: 12, col: t.ink, bold: true }); if (L.mouse && Math.abs(L.mouse.y - y) < 7) hv = i; });
      L.spots = ly.map(function (y) { return [b.x + b.w, y]; });
      if (hv >= 0 && L.mouse.x > b.x) S.tip(ctx, w, h, L.mouse.x, L.mouse.y, ['Learning rate ' + D[hv][0], D[hv][1]]);
    };
    L.out('<table><tr><th>Learning rate</th><th>Playbook result</th></tr>' + D.map(function (d, i) { return '<tr><td><b>' + d[0] + '</b></td><td>' + (i === 3 ? '<span class="no">' : (i === 0 ? '<span class="meh">' : '<span class="ok">')) + d[1] + '.</span></td></tr>'; }).join('') + '</table>');
  })();

  /* ---- schedules ---- */
  (function () {
    var L = S.lab('sched', { title: 'Three schedules, and what happens when the plan changes', tag: 'Computed from the formula', height: 320, caption: 'Schedule shapes with a peak of 2e-4. Warmup is drawn as 2% of the run so that it is visible; 2,000 steps of SmolLM3\'s run would be about 0.04%. The multi-step drops follow DeepSeek LLM\'s published factors.' });
    if (!L) return;
    L.seg('k', 'Schedule', [['cos', 'Cosine'], ['wsd', 'WSD'], ['ms', 'Multi-step']], 'wsd')
      .slider('d', 'WSD decay window', 5, 30, 5, 10, function (v) { return v + '% of the run'; })
      .toggle('ext', 'Decide mid-run to train 25% longer', false);
    var PK = 2e-4, WU = 0.02;
    function lr(kind, x, T, dec) { // x and T in units of the originally planned run
      if (x < WU) return PK * x / WU;
      if (x > T) return null;
      if (kind === 'cos') return PK * (0.05 + 0.95 * 0.5 * (1 + Math.cos(Math.PI * (x - WU) / (T - WU))));
      if (kind === 'wsd') { var st = T * (1 - dec); return x < st ? PK : PK * (1 - 0.95 * (x - st) / (T - st)); }
      return x < 0.8 * T ? PK : (x < 0.9 * T ? PK * 0.316 : PK * 0.1);
    }
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), b = { x: 52, y: 30, w: w - 72, h: h - 84 }, dec = s.d / 100, T = s.ext ? 1.25 : 1, i;
      var A = S.axes(ctx, b, { x0: 0, x1: 1.25, y0: 0, y1: 2.2e-4, xt: [0, 0.25, 0.5, 0.75, 1, 1.25], xf: function (v) { return Math.round(v * 100) + '%'; }, yt: [0, 1e-4, 2e-4], yf: function (v) { return v ? v.toExponential(0).replace('e-', 'e-') : '0'; }, xl: 'training progress (100% = the original plan)', yl: 'learning rate' });
      S.path(ctx, [[A.X(1), b.y], [A.X(1), b.y + b.h]], t.mut, 1, [3, 4]);
      S.text(ctx, 'planned end', A.X(1) - 5, b.y + 9, { size: 11, align: 'right' });
      var pts = [], old = [], x, v;
      if (s.ext && s.k === 'cos') {
        for (i = 0; i <= 200; i++) { x = i / 200; old.push([A.X(x), A.Y(lr('cos', x, 1, dec))]); }
        S.path(ctx, old, S.rgba(t.c[0], 0.45), 2, [5, 4]);
        for (i = 0; i <= 250; i++) { x = i / 200; v = lr('cos', x, 1.25, dec); pts.push([A.X(x), A.Y(v)]); }
      } else {
        for (i = 0; i <= 250; i++) { x = i / 200; v = lr(s.k, x, T, dec); if (v != null) pts.push([A.X(x), A.Y(v)]); }
      }
      S.path(ctx, pts, t.c[0], 2.6);
      if (L.mouse && L.mouse.x >= b.x && L.mouse.x <= b.x + b.w) {
        x = (L.mouse.x - b.x) / b.w * 1.25; v = lr(s.k, x, T, dec);
        if (v != null) { S.dot(ctx, L.mouse.x, A.Y(v), 4.5, t.c[0], t.panel); S.tip(ctx, w, h, L.mouse.x, L.mouse.y, [Math.round(x * 100) + '% of the planned run', 'learning rate ' + v.toExponential(2)]); }
      }
      var msg;
      if (!s.ext) msg = s.k === 'cos' ? 'Cosine begins to decay straight after warmup. Its shape is fixed by the total length, so that length has to be right from the start.' : (s.k === 'wsd' ? 'The rate stays at its peak for ' + (100 - s.d) + '% of the run. The playbook\'s ablation found 10% and 20% windows both match cosine by the end.' : 'Flat until 80%, then two sharp drops. DeepSeek found splits of 70/15/15 and 60/20/20 can do slightly better.');
      else msg = s.k === 'cos' ? '<span class="no">No clean way to extend.</span> The dashed line is the schedule already followed. The solid line is the schedule the longer run needed from the start. The run is far down the wrong curve.' : '<span class="ok">Nothing is lost.</span> The run was still at its peak rate, so the flat phase continues and the decay starts later.';
      L.kv([[s.k === 'cos' ? 'none' : (s.k === 'wsd' ? (100 - s.d) + '%' : '80%'), 'of the run at peak rate'], [s.k === 'cos' ? 'no' : 'yes', 'can be extended mid-run']], msg);
    };
  })();

  /* ---- batch noise ---- */
  (function () {
    var L = S.lab('batch', { title: 'Bigger batches give steadier updates', sim: true, height: 320, caption: 'Each dot is where one weight update would land, starting from the cross, for a different random batch. The arrow is the update the full dataset would give at the learning rate in use. The cloud is a simulation of the variance formula above, not a real model.' });
    if (!L) return;
    L.slider('k', 'Batch size', 0, 6, 1, 0, function (v) { return Math.pow(2, v) + '× the starting size'; })
      .toggle('re', 'Rescale the learning rate by √k', false);
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), k = Math.pow(2, s.k), lr = s.re ? Math.sqrt(k) : 1, r = S.rng(11), i;
      /* one unit u for every setting, chosen so the longest step (8x) and its cloud still fit */
      var sd = 1.15, u = Math.min((w - 20) / 22.3, (h - 50) / 14.5), cx = 12 + 2 * u, cy = h - 24 - 2.6 * u;
      var tx = cx + 2.1 * u * lr, ty = cy - 1.05 * u * lr;
      [[cx + 2.1 * u, cy - 1.05 * u], [tx, ty]].forEach(function (c) {
        for (i = 1; i <= 3; i++) { ctx.beginPath(); ctx.arc(c[0], c[1], i * sd * u * 0.9, 0, 6.2832); ctx.strokeStyle = S.rgba(t.mut, 0.3); ctx.lineWidth = 1; ctx.stroke(); }
      });
      for (i = 0; i < 220; i++) {
        var gx = S.gauss(r) * sd * lr / Math.sqrt(k), gy = S.gauss(r) * sd * lr / Math.sqrt(k);
        S.dot(ctx, tx + gx * u, ty + gy * u, 2, S.rgba(t.c[0], 0.55));
      }
      S.path(ctx, [[cx - 7, cy], [cx + 7, cy]], t.ink, 2); S.path(ctx, [[cx, cy - 7], [cx, cy + 7]], t.ink, 2);
      S.path(ctx, [[cx, cy], [tx, ty]], t.c[1], 2.5); S.dot(ctx, tx, ty, 4, t.c[1], t.panel);
      S.text(ctx, 'start', Math.max(cx, 20), cy + 16, { align: 'center', size: 11.5, col: t.ink });
      S.text(ctx, w < 520 ? 'gray rings: starting spread' : 'gray rings: spread at the starting batch size', 12, 16, { size: 11.5 });
      var spread = lr / Math.sqrt(k);
      L.kv([[k + '×', 'batch size'], [S.num(lr, 2) + '×', 'learning rate'], [S.num(lr, 2) + '×', 'distance per update'], [S.num(spread, 2) + '×', 'spread of the updates']],
        s.re ? (k === 1 ? 'Raise the batch size to see the trade.' : '<span class="ok">Same spread, longer step.</span> With ' + k + '× the data per update, each step travels ' + S.num(lr, 2) + '× as far at the original noise level, so the same loss is reached in fewer updates.') : (k === 1 ? 'The starting point. Raise the batch size to see the cloud tighten.' : 'The cloud is ' + S.num(1 / spread, 1) + '× tighter but each step is no longer, so the extra data per update is partly wasted. Turn on rescaling.'));
    };
  })();

  /* ---- params vs tokens ---- */
  (function () {
    var L = S.lab('scale', { title: 'Model size against training data', tag: 'Playbook data', height: 420, caption: 'Each dot is a model from the playbook\'s tables. N counts active parameters, the ones each token passes through; for mixture-of-experts models the total is larger and is listed with the dot. Dashed lines join combinations with the same compute, from C ≈ 6 × N × D. Both axes are logarithmic. Hover or tap a dot for details.' });
    if (!L) return;
    var D = [['GPT-3', 175e9, 300e9, 1, 'as trained'], ['GPT-3, Chinchilla-optimal', 175e9, 3.7e12, 3, 'what the revised laws recommend'], ['SmolLM3', 3e9, 11e12, 0, 'heavily overtrained by design'], ['OLMo 2 7B', 7e9, 5e12, 2, ''], ['DeepSeek 7B', 7e9, 2e12, 2, ''], ['DeepSeek 67B', 67e9, 2e12, 2, ''], ['DeepSeek-V2', 21e9, 8.1e12, 2, 'mixture of experts, 236B in total'], ['MiniMax-01', 45.9e9, 11.4e12, 2, 'mixture of experts, 456B in total'], ['DeepSeek-V3', 37e9, 14.8e12, 2, 'mixture of experts, 671B in total'], ['Kimi K2', 32e9, 15.5e12, 2, 'mixture of experts, 1T in total']];
    L.draw = function (ctx, w, h) {
      var t = S.t(), b = { x: 52, y: 30, w: w - 74, h: h - 84 };
      var A = S.axes(ctx, b, { x0: 1e9, x1: 1e12, y0: 1e11, y1: 5e13, logx: true, logy: true, xt: [1e9, 1e10, 1e11, 1e12], yt: [1e11, 1e12, 1e13], xf: function (v) { return S.fmt(v, 0); }, yf: function (v) { return S.fmt(v, 0); }, xl: 'active parameters (N)', yl: 'training tokens (D)' });
      ctx.save(); ctx.beginPath(); ctx.rect(b.x, b.y, b.w, b.h); ctx.clip();
      [1e22, 1e23, 1e24, 1e25].forEach(function (C) {
        S.path(ctx, [[A.X(1e9), A.Y(C / 6e9)], [A.X(3e12), A.Y(C / 18e12)]], S.rgba(t.mut, 0.55), 1, [4, 4]);
        var nx = C / 1.2e12; if (nx > 6e11) nx = 6e11; var ny = C / 6 / nx;
        S.text(ctx, '10^' + Math.round(Math.log10(C)) + (w < 520 ? '' : ' FLOPs'), A.X(nx) - 6, A.Y(ny) + 9, { size: 10.5, align: 'right' });
      });
      ctx.restore();
      var cols = [t.c[0], t.c[1], t.c[2], t.c[1]], hit = null, best = 14;
      S.path(ctx, [[A.X(175e9), A.Y(300e9)], [A.X(175e9), A.Y(3.7e12)]], t.c[1], 1.5, [2, 3]);
      L.spots = D.map(function (d) { return [A.X(d[1]), A.Y(d[2])]; });
      D.forEach(function (d) {
        var x = A.X(d[1]), y = A.Y(d[2]);
        if (d[3] === 3) { S.dot(ctx, x, y, 6, t.panel, t.c[1]); ctx.beginPath(); ctx.arc(x, y, 5, 0, 6.2832); ctx.strokeStyle = t.c[1]; ctx.lineWidth = 2; ctx.stroke(); }
        else S.dot(ctx, x, y, d[3] === 0 ? 7 : 5.5, cols[d[3]], t.panel);
        if (L.mouse) { var dd = Math.hypot(L.mouse.x - x, L.mouse.y - y); if (dd < best) { best = dd; hit = d; } }
      });
      var lab = function (d, dx, dy, al) { S.text(ctx, d[0], A.X(d[1]) + dx, A.Y(d[2]) + dy, { size: 11.5, col: t.ink, bold: d[3] === 0, align: al || 'left' }); };
      lab(D[2], 11, 0); lab(D[0], 0, 16, 'center'); lab(D[9], -9, -12, 'right');
      if (w >= 520) { lab(D[1], -10, 0, 'right'); }
      if (hit) S.tip(ctx, w, h, A.X(hit[1]), A.Y(hit[2]), [hit[0], S.fmt(hit[1], 1) + ' active parameters, ' + S.fmt(hit[2], 1) + ' tokens', S.num(hit[2] / hit[1], hit[2] / hit[1] < 10 ? 1 : 0) + ' tokens per active parameter', '≈ ' + (6 * hit[1] * hit[2]).toExponential(1).replace('e+', ' × 10^') + ' FLOPs'].concat(hit[4] ? [hit[4]] : []));
    };
    L.out('<div class="legend"><span><i style="background:var(--s1)"></i>SmolLM3</span><span><i style="background:var(--s2)"></i>GPT-3 (hollow: Chinchilla-optimal)</span><span><i style="background:var(--s3)"></i>other recent models</span></div>' +
      '<div class="kv" style="margin-top:8px"><div><b>1.7</b><span>tokens per parameter, GPT-3</span></div><div><b>21</b><span>tokens per parameter, Chinchilla-optimal</span></div><div><b>3,667</b><span>tokens per parameter, SmolLM3</span></div></div>');
  })();
})();
