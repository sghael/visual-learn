/* Chapter 8: four case files, tensor-parallel seeds, loss spikes, long-context ladder. */
(function () {
  'use strict';

  /* ---- four mysteries ---- */
  (function () {
    var L = S.lab('cases', { title: 'Case files', sim: true, height: 320, caption: 'The traces are drawn to match the playbook\'s description of each symptom. They are not the run\'s logged data.' });
    if (!L) return;
    L.seg('c', 'Case', [[0, '1 · Slow storage'], [1, '2 · Growing index'], [2, '3 · Noisy loss'], [3, '4 · Twin seeds']], 0)
      .toggle('fix', 'Apply the fix', false);
    var TXT = [
      ['Throughput collapsed within hours of launch, then recovered, then collapsed again.',
        'The drops lined up with spikes in disk read latency. The ablations had used a small dataset; the real one was about 24 TB.',
        'The network file system was moving data shards out to S3 to free space, then fetching them back when the loader asked for them.',
        'Copy the whole dataset to each node\'s local NVMe drives (eight 3.5 TB drives in RAID). Keep one spare node with the data already loaded. A fresh download from S3 took 3 hours; a copy from another node took 1.5.'],
      ['With storage fixed, the drops continued and grew sharper as training went on.',
        'The same drops appeared on a single node, which ruled out hardware. The one remaining difference from the ablations was the number of steps: about 3.2M instead of 32k.',
        'The data loader built an index whose size grew with the step count. At 3.2M steps it became huge and overflowed shared memory.',
        'Replace the loader with the one that had already carried SmolLM2 through a full run.'],
      ['Throughput was now steady, but the loss curve was visibly noisier than before.',
        'The replacement loader read each document from start to finish, in order.',
        'One long, low-quality file (often code) could fill an entire batch, so consecutive batches were unrepresentative.',
        'Shuffle the tokenized sequences offline before training. It takes about an hour, and each pass over the data uses a different seed.'],
      ['Two smooth days. Then, at about 1T tokens, the 3B model scored below where the smaller SmolLM2 1.7B had been at the same point. The loss curve looked normal.',
        'The only setting never tested in ablations was tensor parallelism, splitting each layer across 2 GPUs. A test on the 1.7B model, with and without it, showed higher loss with it.',
        'Both GPUs initialized their half of each layer from the same random seed. The two halves started identical.',
        'Give each GPU its own seed, and restart the run.']
    ];
    function series(c, fix, w) {
      var r = S.rng(11 + c * 7), n = 220, a = [], b = [], i, x, v, u;
      var sp = [0.13, 0.31, 0.38, 0.56, 0.74, 0.88];
      for (i = 0; i < n; i++) {
        x = i / (n - 1);
        if (c === 0) {
          u = 0; sp.forEach(function (s) { u += Math.exp(-Math.pow((x - s) / 0.016, 2)); }); if (fix) u = 0;
          a.push([x, S.clamp(1 - 0.62 * u + (r() - 0.5) * 0.03, 0, 1.1)]); b.push([x, 1 + 9 * u + r() * 0.4]);
        } else if (c === 1) {
          u = fix ? 0 : Math.pow(Math.max(0, Math.sin(x * Math.PI * 9)), 10 + 60 * x) * (0.15 + 0.7 * x);
          a.push([x, S.clamp(1 - u + (r() - 0.5) * 0.03, 0, 1.1)]);
        } else if (c === 2) {
          v = 2.5 + 1.3 * Math.exp(-x * 5);
          u = fix ? S.gauss(r) * 0.018 : S.gauss(r) * 0.07 + (r() < 0.05 ? 0.25 + r() * 0.3 : 0);
          a.push([x, v + u]);
        } else {
          v = 2.45 + 1.4 * Math.exp(-x * 5);
          a.push([x, v + S.gauss(r) * 0.012]); b.push([x, v + (fix ? 0.004 : 0.16 * (1 - Math.exp(-x * 8))) + S.gauss(r) * 0.012]);
        }
      }
      return [a, b];
    }
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), d = series(s.c, s.fix, w), A, B, bx, m = function (arr, ax) { return arr.map(function (p) { return [ax.X(p[0]), ax.Y(p[1])]; }); };
      if (s.c === 0) {
        bx = { x: 50, y: 22, w: w - 70, h: h * 0.42 };
        A = S.axes(ctx, bx, { x0: 0, x1: 1, y0: 0, y1: 1.1, xt: [], yt: [0, 0.5, 1], yf: function (v) { return Math.round(v * 100) + '%'; }, yl: 'throughput vs expected' });
        S.path(ctx, m(d[0], A), t.c[0], 2);
        var b2 = { x: 50, y: 22 + h * 0.42 + 44, w: w - 70, h: h - (22 + h * 0.42 + 44) - 44 };
        B = S.axes(ctx, b2, { x0: 0, x1: 1, y0: 0, y1: 12, xt: [0, 0.25, 0.5, 0.75, 1], xf: function (v) { return Math.round(v * 24) + 'h'; }, yt: [0, 5, 10], yf: function (v) { return v + '×'; }, yl: 'disk read latency', xl: 'time since launch' });
        S.path(ctx, m(d[1], B), t.c[1], 2);
      } else {
        bx = { x: 50, y: 26, w: w - 70 - (s.c === 3 ? 0 : 0), h: h - 80 };
        if (s.c === 1) {
          A = S.axes(ctx, bx, { x0: 0, x1: 1, y0: 0, y1: 1.1, xt: [0, 0.25, 0.5, 0.75, 1], xf: function (v) { return v ? S.num(v * 3.2, 1) + 'M' : '0'; }, yt: [0, 0.5, 1], yf: function (v) { return Math.round(v * 100) + '%'; }, yl: 'throughput vs expected', xl: 'training steps' });
          S.path(ctx, m(d[0], A), t.c[0], 2);
          S.path(ctx, [[A.X(0.01), bx.y], [A.X(0.01), bx.y + bx.h]], t.mut, 1, [3, 3]);
          S.text(ctx, 'ablations ended here (32k steps)', A.X(0.01) + 6, bx.y + bx.h - 12, { size: 11 });
        } else if (s.c === 2) {
          A = S.axes(ctx, bx, { x0: 0, x1: 1, y0: 2.2, y1: 4, xt: [], yt: [2.5, 3, 3.5, 4], yl: 'training loss', xl: 'training steps' });
          S.path(ctx, m(d[0], A), t.c[0], 1.6);
        } else {
          A = S.axes(ctx, bx, { x0: 0, x1: 1, y0: 2.2, y1: 4, xt: [], yt: [2.5, 3, 3.5, 4], yl: 'training loss (1.7B test model)', xl: 'training steps' });
          S.path(ctx, m(d[0], A), t.c[0], 2); S.path(ctx, m(d[1], A), t.c[1], 2);
          var lx = bx.x + bx.w - 8;
          S.dot(ctx, lx - 190, bx.y + 14, 5, t.c[1]); S.text(ctx, s.fix ? 'tensor parallel, seed + rank' : 'tensor parallel, same seed', lx - 180, bx.y + 14, { size: 12, col: t.ink });
          S.dot(ctx, lx - 190, bx.y + 34, 5, t.c[0]); S.text(ctx, 'no tensor parallelism', lx - 180, bx.y + 34, { size: 12, col: t.ink });
        }
      }
      var T = TXT[s.c];
      L.out('<ol class="steps"><li><b>Symptom.</b> ' + T[0] + '</li><li><b>Clue.</b> ' + T[1] + '</li><li class="cause"><b>Cause.</b> ' + T[2] + '</li><li class="fix"><b>Fix.</b> ' + T[3] + '</li></ol>');
    };
  })();

  /* ---- TP seeds ---- */
  (function () {
    var L = S.lab('seeds', { title: 'Two halves of one layer at initialization', tag: 'Computed demo', height: 250, caption: 'Each grid is a small weight matrix filled from a random-number generator. The correlation is computed from the numbers shown. The real layers are far larger; the effect is the same.' });
    if (!L) return;
    var seed = 42;
    L.toggle('fix', 'Use seed + rank', false).button('New seed', function () { seed += 17; });
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), R = 9, C = 14, gap = 28, gw = Math.min(300, (w - 32 - gap) / 2), cs = gw / C, gh = cs * R, x0 = (w - gw * 2 - gap) / 2, y0 = 44, k, i, j;
      var m = [], hov = null;
      for (k = 0; k < 2; k++) { var r = S.rng(seed + (s.fix ? k : 0)), a = []; for (i = 0; i < R * C; i++) a.push(S.gauss(r)); m.push(a); }
      for (k = 0; k < 2; k++) {
        var gx = x0 + k * (gw + gap);
        if (!k) { L.spots = []; L.spotCols = C; for (i = 0; i < R * C; i++) L.spots.push([gx + (i % C + 0.5) * cs, y0 + (Math.floor(i / C) + 0.5) * cs]); }
        S.text(ctx, 'GPU rank ' + k, gx, 18, { size: 12.5, col: t.ink, bold: true });
        S.text(ctx, 'seed ' + (seed + (s.fix ? k : 0)), gx, 34, { size: 11.5 });
        for (i = 0; i < R; i++) for (j = 0; j < C; j++) {
          var v = S.clamp(m[k][i * C + j] / 2.2, -1, 1);
          ctx.fillStyle = S.mix(t.soft, v < 0 ? t.c[0] : t.c[1], Math.abs(v));
          ctx.fillRect(gx + j * cs + 0.5, y0 + i * cs + 0.5, cs - 1, cs - 1);
          if (L.mouse && L.mouse.x >= gx + j * cs && L.mouse.x < gx + (j + 1) * cs && L.mouse.y >= y0 + i * cs && L.mouse.y < y0 + (i + 1) * cs) hov = [i, j];
        }
      }
      if (hov) {
        for (k = 0; k < 2; k++) { ctx.strokeStyle = t.ink; ctx.lineWidth = 2; ctx.strokeRect(x0 + k * (gw + gap) + hov[1] * cs, y0 + hov[0] * cs, cs, cs); }
        var q = hov[0] * C + hov[1];
        S.tip(ctx, w, h, L.mouse.x, L.mouse.y, ['Row ' + (hov[0] + 1) + ', column ' + (hov[1] + 1), 'rank 0: ' + S.num(m[0][q], 2), 'rank 1: ' + S.num(m[1][q], 2)]);
      }
      var ly = y0 + gh + 22;
      S.dot(ctx, x0 + 6, ly, 5, t.c[0]); S.text(ctx, 'negative weight', x0 + 16, ly, { size: 11.5 });
      S.dot(ctx, x0 + 126, ly, 5, t.c[1]); S.text(ctx, 'positive weight', x0 + 136, ly, { size: 11.5 });
      var n = R * C, ma = 0, mb = 0, sa = 0, sb = 0, sab = 0;
      for (i = 0; i < n; i++) { ma += m[0][i] / n; mb += m[1][i] / n; }
      for (i = 0; i < n; i++) { sa += Math.pow(m[0][i] - ma, 2); sb += Math.pow(m[1][i] - mb, 2); sab += (m[0][i] - ma) * (m[1][i] - mb); }
      var cor = sab / Math.sqrt(sa * sb);
      L.kv([[S.num(cor, 2), 'correlation between the halves'], [s.fix ? 'different' : 'identical', 'starting weights']],
        s.fix ? '<span class="ok">Independent halves.</span> Each rank adds its own number to the seed, so the two halves explore different directions from the first step.' : '<span class="no">The second half is a copy of the first.</span> The model starts with half the variety it should have. The loss still falls, which is why only evaluations caught it.');
    };
  })();

  /* ---- loss spikes ---- */
  (function () {
    var L = S.lab('spikes', { title: 'Four ways a loss spike can end', sim: true, height: 280, caption: 'Shapes follow the playbook\'s classification of spikes. The curves are drawn, not measured.' });
    if (!L) return;
    L.seg('k', 'After the spike', [[0, 'Fast recovery'], [1, 'Slow recovery'], [2, 'Divergence'], [3, 'Plateau']], 0);
    var MSG = [
      ['<span class="ok">Recoverable.</span>', 'The loss returns to its old path within a few steps. Keep training and keep watching. No action is needed.'],
      ['<span class="meh">Recoverable, at a cost.</span>', 'The loss comes back, but only after a long stretch of wasted compute. Consider rewinding to the last checkpoint before the spike and skipping the batches that caused it.'],
      ['<span class="no">Not recoverable.</span>', 'The loss keeps rising. Stop, rewind to a checkpoint, and change something: skip data, lower the learning rate or tighten gradient clipping.'],
      ['<span class="no">Not recoverable.</span>', 'The loss settles at a worse level and stays there. Training on will not repair it. Rewind and intervene.']
    ];
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), b = { x: 46, y: 22, w: w - 66, h: h - 74 }, r = S.rng(5), i, n = 260, pts = [], ref = [], x, base, v, sx = 0.42;
      var A = S.axes(ctx, b, { x0: 0, x1: 1, y0: 2, y1: 5, xt: [], yt: [2, 3, 4, 5], yl: 'training loss', xl: 'training steps' });
      for (i = 0; i < n; i++) {
        x = i / (n - 1); base = 2.4 + 1.6 * Math.exp(-x * 4); v = base; var dx = x - sx;
        if (dx >= 0) {
          if (s.k === 0) v = base + 1.7 * Math.exp(-dx / 0.012);
          else if (s.k === 1) v = base + 1.7 * Math.exp(-dx / 0.14);
          else if (s.k === 2) v = base + 1.2 + dx * 6;
          else v = base + 1.1 * (0.75 + 0.25 * Math.exp(-dx / 0.03)) + (2.72 - base) * 0.6;
        }
        ref.push([A.X(x), A.Y(base)]);
        pts.push([A.X(x), A.Y(Math.min(5, v + S.gauss(r) * 0.02))]);
      }
      S.path(ctx, ref, t.mut, 1.2, [4, 4]);
      S.path(ctx, pts, t.c[0], 2);
      S.text(ctx, 'spike', A.X(sx) - 6, A.Y(4.4), { size: 11.5, align: 'right' });
      S.text(ctx, 'path without the spike', b.x + b.w - 4, ref[n - 1][1] + 14, { size: 11, align: 'right' });
      L.out('<div class="verdict">' + MSG[s.k][0] + ' ' + MSG[s.k][1] + '</div>');
    };
  })();

  /* ---- long context ladder ---- */
  (function () {
    var L = S.lab('ctx', { title: 'SmolLM3\'s context ladder', tag: 'Playbook data', height: 300, caption: 'Bar length is on a logarithmic scale: each step to the right doubles the context. Hover or tap a row for details.' });
    if (!L) return;
    var R = [
      [4096, '4k', 0, 'Main pretraining', 'All three pretraining stages, 11T tokens.'],
      [32768, '32k', 0, 'Trained: 50B tokens', 'Fresh learning-rate schedule. RoPE base raised to 2M.'],
      [65536, '64k', 0, 'Trained: 50B tokens', 'Fresh learning-rate schedule. RoPE base raised to 5M.'],
      [131072, '128k', 1, 'YaRN, no training', 'RoPE frequencies rescaled at inference, starting from the 64k checkpoint.'],
      [262144, '256k', 2, 'Performance degraded', 'YaRN pushed one doubling further. The playbook reports degraded results here.']
    ];
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), left = 54, right = w - 16, top = 40, rh = (h - top - 40) / R.length, hov = -1;
      var cols = [t.c[0], t.c[1], S.mix(t.soft, t.mut, 0.45)];
      var X = function (v) { return left + (right - left) * (Math.log(v / 2048) / Math.log(262144 / 2048)); };
      [[cols[0], 'trained'], [cols[1], 'extrapolated'], [cols[2], 'degraded']].forEach(function (g, i) { S.dot(ctx, left + 6 + i * 104, 18, 5, g[0]); S.text(ctx, g[1], left + 16 + i * 104, 18, { size: 11.5 }); });
      L.spots = R.map(function (r, i) { return [left, top + (i + 0.5) * rh]; });
      R.forEach(function (r, i) {
        var y = top + i * rh, bw = X(r[0]) - left;
        if (L.mouse && L.mouse.y >= y && L.mouse.y < y + rh) hov = i;
        S.text(ctx, r[1], left - 10, y + rh / 2, { align: 'right', col: t.ink, bold: true, size: 13 });
        S.rr(ctx, left, y + 5, bw, rh - 10, 4); ctx.fillStyle = cols[r[2]]; ctx.fill();
        if (i === hov) { ctx.strokeStyle = t.ink; ctx.lineWidth = 1.5; S.rr(ctx, left, y + 5, bw, rh - 10, 4); ctx.stroke(); }
        var inside = bw > 190;
        S.text(ctx, r[3], inside ? left + 10 : left + bw + 8, y + rh / 2, { size: 12, col: inside && r[2] < 2 ? '#ffffff' : t.ink });
      });
      if (hov >= 0) S.tip(ctx, w, h, L.mouse.x, L.mouse.y, [S.comma(R[hov][0]) + ' tokens', R[hov][3], R[hov][4]]);
      var q = R[hov >= 0 ? hov : 2];
      L.out('<div class="result"><h5>' + q[1] + ' context (' + S.comma(q[0]) + ' tokens): ' + q[3] + '</h5><p>' + q[4] + '</p></div>');
    };
  })();
})();
