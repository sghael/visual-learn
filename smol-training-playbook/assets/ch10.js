/* Chapter 10: bandwidth ladder, roofline, 3D cluster, GPU count, Amdahl's law. */
(function () {
  'use strict';

  /* ---- bandwidth ladder ---- */
  (function () {
    var L = S.lab('ladder', { title: 'Bandwidth at every level', tag: 'Playbook measurements', height: 430, caption: 'Bar length is logarithmic: each gridline is ten times the one before. Values are the playbook\'s measurements on its AWS P5 nodes; storage figures were reported in GiB/s and are converted to GB/s for a common axis. The cache figures are approximate. Hover or tap a row for details.' });
    if (!L) return;
    var R = [
      ['L1 cache / shared memory', 31000, 0, '~31 TB/s', 'Small, fast memory beside each compute unit.'],
      ['L2 cache', 13000, 0, '~13 TB/s', 'Shared across the whole chip.'],
      ['HBM main memory', 3350, 0, '3.35 TB/s', 'The 80 GB where weights and activations live.'],
      ['NVLink, same node', 786, 1, '786 GB/s', 'Direct GPU-to-GPU link. 85% of its 900 GB/s specification.'],
      ['All-reduce, 3–16 nodes', 335, 1, '320–350 GB/s', 'Summing gradients across nodes. 480 GB/s inside one node.'],
      ['All-to-all, 3–16 nodes', 51, 1, '45–58 GB/s', 'Every GPU sends to every other. 344 GB/s inside one node.'],
      ['EFA network, point to point', 42, 1, '42–43 GB/s', 'One GPU to one GPU on another node; about 21 GB/s at 5 or more nodes.'],
      ['PCIe, CPU to GPU', 14.2, 2, '14.2 GB/s', 'The path the CPU uses to send data and launch work.'],
      ['Local NVMe RAID', 28.55, 3, '26.59 GiB/s', 'Eight 3.5 TB drives in each node.'],
      ['WekaFS network storage', 4.52, 3, '4.21 GiB/s', 'Shared file system.'],
      ['FSx Lustre', 1.21, 3, '1.13 GiB/s', 'Shared file system.'],
      ['EBS volume', 1.18, 3, '~1.1 GiB/s', 'The root disk.']
    ];
    var G = ['inside the GPU', 'between GPUs', 'CPU link', 'storage'];
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), nar = w < 520, left = nar ? 16 : 196, right = w - (nar ? 16 : 90), top = nar ? 48 : 40, rh = (h - top - 30) / R.length, hov = -1, lx = 16;
      var X = function (v) { return left + (right - left) * (Math.log(v) / Math.LN10) / 5; };
      G.forEach(function (g, k) { var ly = nar && k > 1 ? 30 : 14; if (nar && k === 2) lx = 16; S.dot(ctx, lx + 5, ly, 5, t.c[k]); S.text(ctx, g, lx + 14, ly, { size: 11.5 }); lx += g.length * 6.4 + 30; });
      [1, 10, 100, 1000, 10000, 100000].forEach(function (v, k) { S.path(ctx, [[X(v), top], [X(v), h - 26]], t.line, 1); if (nar && k % 2 === 0 && k) return; if (nar && k === 1) return; S.text(ctx, v >= 1000 ? v / 1000 + ' TB/s' : v + ' GB/s', X(v), h - 14, { size: 10.5, align: v === 1 ? 'left' : (v === 100000 ? 'right' : 'center') }); });
      L.spots = R.map(function (r, i) { return [left, top + (i + 0.5) * rh]; });
      R.forEach(function (r, i) {
        var y = top + i * rh, bh = nar ? Math.min(12, rh - 16) : rh - 9, by = nar ? y + 14 : y + 4.5, bw = Math.max(3, X(r[1]) - left);
        if (L.mouse && L.mouse.y >= y && L.mouse.y < y + rh) hov = i;
        if (nar) S.text(ctx, r[0] + ' · ' + r[3], left, y + 6, { size: 11, col: t.ink });
        else { S.text(ctx, r[0], left - 10, y + rh / 2, { size: 12, col: t.ink, align: 'right' }); S.text(ctx, r[3], left + bw + 8, y + rh / 2, { size: 11.5, col: t.ink }); }
        S.rr(ctx, left, by, bw, bh, 3); ctx.fillStyle = t.c[r[2]]; ctx.fill();
        if (i === hov) { ctx.strokeStyle = t.ink; ctx.lineWidth = 1.5; S.rr(ctx, left, by, bw, bh, 3); ctx.stroke(); }
      });
      if (hov >= 0) S.tip(ctx, w, h, L.mouse.x, L.mouse.y, [R[hov][0], R[hov][3], R[hov][4]]);
      L.out('<div class="verdict">From the GPU\'s own cache to a network disk is a factor of roughly 25,000. A training job is only as fast as the slowest link it depends on in each step.</div>');
    };
  })();

  /* ---- roofline ---- */
  (function () {
    var L = S.lab('roof', { title: 'The roofline of an H100', tag: 'Computed from published limits', height: 340, caption: 'The roof is drawn from two published numbers: the rated compute peak, without sparsity in both formats, and the 3.35 TB/s bandwidth of main memory. The ridge point is their ratio. Both axes are logarithmic. The marker is a hypothetical piece of code at the chosen intensity; real code lands on or below the roof.' });
    if (!L) return;
    L.seg('p', 'Number format', [[990, 'BF16 (990 TFLOPs)'], [1979, 'FP8 (1,979 TFLOPs)']], 990)
      .slider('ai', 'Arithmetic intensity', 0, 4, 0.05, 1.5, function (v) { var x = Math.pow(10, v); return (x < 10 ? S.num(x, 1) : Math.round(x)) + ' FLOPs per byte'; });
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), b = { x: 58, y: 22, w: w - 78, h: h - 76 }, bw = 3.35, ridge = s.p / bw, x = Math.pow(10, s.ai), v = Math.min(s.p, x * bw);
      var A = S.axes(ctx, b, { x0: 1, x1: 10000, y0: 1, y1: 10000, logx: true, logy: true, xt: [1, 10, 100, 1000, 10000], yt: [1, 10, 100, 1000, 10000], xf: function (q) { return S.comma(q); }, yf: function (q) { return S.comma(q); }, yl: 'achievable TFLOPs', xl: 'arithmetic intensity, FLOPs per byte' });
      ctx.fillStyle = S.rgba(t.c[1], 0.08); ctx.fillRect(b.x, b.y, A.X(ridge) - b.x, b.h);
      ctx.fillStyle = S.rgba(t.c[0], 0.08); ctx.fillRect(A.X(ridge), b.y, b.x + b.w - A.X(ridge), b.h);
      S.text(ctx, 'memory-bound', b.x + 8, b.y + b.h - 12, { size: 11.5 });
      S.text(ctx, 'compute-bound', b.x + b.w - 8, b.y + b.h - 12, { size: 11.5, align: 'right' });
      S.path(ctx, [[A.X(1), A.Y(bw)], [A.X(ridge), A.Y(s.p)], [A.X(10000), A.Y(s.p)]], t.ink, 2.5);
      S.path(ctx, [[A.X(ridge), A.Y(s.p)], [A.X(ridge), b.y + b.h]], t.mut, 1, [3, 4]);
      S.text(ctx, 'ridge: ' + Math.round(ridge), A.X(ridge) + 6, b.y + b.h - 30, { size: 11.5, col: t.ink });
      S.dot(ctx, A.X(x), A.Y(v), 6.5, x < ridge ? t.c[1] : t.c[0], t.panel);
      if (L.mouse && L.mouse.x >= b.x && L.mouse.x <= b.x + b.w) {
        var mx = Math.pow(10, (L.mouse.x - b.x) / b.w * 4), mv = Math.min(s.p, mx * bw);
        S.tip(ctx, w, h, L.mouse.x, L.mouse.y, [Math.round(mx) + ' FLOPs per byte', 'ceiling ' + Math.round(mv) + ' TFLOPs', mx < ridge ? 'limited by memory' : 'limited by compute']);
      }
      L.kv([[Math.round(v) + ' TFLOPs', 'ceiling at this intensity'], [Math.round(v / s.p * 100) + '%', 'of the rated peak'], [Math.round(ridge), 'FLOPs per byte at the ridge']],
        (x < ridge ? '<span class="meh">Memory-bound.</span> The code cannot be fed fast enough. Moving less data helps; more compute does not.' : '<span class="ok">Compute-bound.</span> Data arrives fast enough, and the processor is the limit.') +
        (s.p === 1979 ? ' With FP8 the rated peak doubles, so the ridge moves right and more code becomes memory-bound. The playbook measured 1,210 to 1,457 TFLOPs on FP8 matrix multiplication, 61 to 74% of this peak.' : ''));
    };
  })();

  /* ---- 3D cluster ---- */
  (function () {
    var L = S.lab('cluster', { title: '384 GPUs, arranged', tag: 'Playbook configuration', height: 400, caption: 'Each slab is a node; each block on it is one H100. Blocks of the same color on a node hold one copy of the model between them. Drag to rotate, or focus the figure and use the arrow keys. The batch arithmetic is the playbook\'s formula; the 74 GB memory estimate is for the unsplit model.' });
    if (!L) return;
    L.seg('tp', 'Tensor parallelism', [[1, 'TP 1'], [2, 'TP 2'], [4, 'TP 4'], [8, 'TP 8']], 2)
      .slider('mbs', 'Sequences per replica', 2, 5, 1, 3, function (v) { return v + ' × 4,096 tokens'; })
      .toggle('hot', 'One throttled GPU', false);
    var sc = S.scene(L, { yaw: -0.6, pitch: 0.62, dist: 17, spin: 0.0012 });
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), nx = 8, nz = 6, i, j, g, pal = [t.c[0], t.c[1], t.c[2], t.c[3]];
      sc.zoom = Math.min(0.74, w / (Math.min(w, h * 1.25) * 1.3));
      sc.begin(w, h);
      for (i = 0; i < nx; i++) for (j = 0; j < nz; j++) {
        var cx = (i - 3.5) * 1.75, cz = (j - 2.5) * 2.3;
        sc.box([cx, -0.08, cz], [1.45, 0.1, 2.0], S.mix(t.soft, t.mut, 0.25));
        for (g = 0; g < 8; g++) {
          var rep = Math.floor(g / s.tp), col = pal[rep % pal.length];
          if (s.hot && i === 5 && j === 2 && g === 3) col = t.bad;
          else if (s.hot) col = S.mix(col, t.soft, 0.55);
          sc.box([cx + (g % 2 ? 0.34 : -0.34), 0.17, cz + (Math.floor(g / 2) - 1.5) * 0.46], [0.5, 0.34, 0.34], col);
        }
      }
      if (s.hot) sc.text([(5 - 3.5) * 1.75 + 0.34, 0.5, (2 - 2.5) * 2.3 - 0.23], 'throttled', { dy: -14, align: 'center', size: 12, col: t.ink, bold: true });
      sc.flush(ctx); sc.hint(ctx);
      var dp = 384 / s.tp, gbs = dp * s.mbs * 4096;
      var v = s.tp === 1 ? '<span class="meh">No splitting.</span> The whole model sits on each GPU, where the estimate peaks at 74 GB of 80 GB. The playbook judged that too close to the limit.'
        : (s.tp === 2 && s.mbs === 3 ? '<span class="ok">SmolLM3\'s configuration.</span> Pairs of GPUs share a model over NVLink; 192 replicas synchronize over the network once per step.'
          : 'Each model copy is split over ' + s.tp + ' GPUs in one node. More splitting frees memory but adds communication inside every layer.');
      if (s.hot) v = '<span class="no">One overheating GPU.</span> In the playbook\'s stress test, all-reduce bandwidth fell from about 350 GB/s to 100 GB/s. Every other GPU waits for the slow one at each synchronization.';
      L.kv([[dp, 'data-parallel replicas'], [S.fmt(gbs, 2), 'tokens per step'], [s.tp, 'GPUs per replica']], v);
    };
    L.animate('Rotate');
  })();

  /* ---- GPU count ---- */
  (function () {
    var L = S.lab('gpus', { title: 'GPU count calculator', tag: 'Computed from the formula', height: 250, caption: 'Uses the playbook\'s inputs: 6 FLOPs per parameter per token, and 720 TFLOPs of measured matrix-multiplication throughput per H100, of which training sustains the share you choose. The curve shows GPU count against training time for the current settings.' });
    if (!L) return;
    L.slider('n', 'Model size', 0.5, 20, 0.5, 3, function (v) { return v + 'B parameters'; })
      .slider('d', 'Training tokens', 1, 40, 1, 11, function (v) { return v + 'T'; })
      .slider('mfu', 'Share of 720 TFLOPs', 10, 50, 1, 30, function (v) { return v + '%'; })
      .slider('wk', 'Training time', 1, 12, 0.5, 4, function (v) { return v + ' weeks'; });
    function need(s, wk) { return 6 * s.n * 1e9 * s.d * 1e12 / (720e12 * s.mfu / 100 * wk * 604800); }
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), b = { x: 56, y: 20, w: w - 76, h: h - 72 }, top = Math.max(100, need(s, 1) * 1.05), pts = [], q, g = need(s, s.wk);
      var A = S.axes(ctx, b, { x0: 1, x1: 12, y0: 0, y1: top, xt: [1, 2, 4, 6, 8, 10, 12], yf: function (v) { return S.comma(Math.round(v)); }, yl: 'H100s needed', xl: 'training time, weeks' });
      for (q = 1; q <= 12.001; q += 0.1) pts.push([A.X(q), A.Y(need(s, q))]);
      S.path(ctx, pts, t.c[0], 2.5);
      S.path(ctx, [[A.X(s.wk), b.y + b.h], [A.X(s.wk), A.Y(g)], [b.x, A.Y(g)]], t.mut, 1, [3, 4]);
      S.dot(ctx, A.X(s.wk), A.Y(g), 6, t.c[0], t.panel);
      if (L.mouse && L.mouse.x >= b.x && L.mouse.x <= b.x + b.w) { var mw = 1 + (L.mouse.x - b.x) / b.w * 11; S.dot(ctx, A.X(mw), A.Y(need(s, mw)), 4, t.ink, t.panel); S.tip(ctx, w, h, L.mouse.x, L.mouse.y, [S.num(mw, 1) + ' weeks', S.comma(Math.ceil(need(s, mw))) + ' GPUs']); }
      var tot = 6 * s.n * 1e9 * s.d * 1e12, e = Math.floor(Math.log(tot) / Math.LN10);
      L.kv([[S.comma(Math.ceil(g)), 'H100s needed'], [S.num(tot / Math.pow(10, e), 2) + ' × 10<sup>' + e + '</sup>', 'total FLOPs'], [Math.round(720 * s.mfu / 100), 'effective TFLOPs per GPU'], [Math.round(720 * s.mfu / 990) + '%', 'MFU, against the 990 peak']],
        s.n === 3 && s.d === 11 && s.mfu === 30 && s.wk === 4 ? '<span class="ok">SmolLM3\'s plan.</span> The formula gives 379. The team secured 384, which is 48 full nodes and divides evenly into pairs.' : 'Halving the time doubles the GPUs. Raising the share is the only lever here that costs no hardware.');
    };
  })();

  /* ---- Amdahl ---- */
  (function () {
    var L = S.lab('amdahl', { title: 'Amdahl\'s law', tag: 'Computed from the formula', height: 320, caption: 'Speedup = 1 ÷ (serial share + parallel share ÷ number of GPUs). Both axes are logarithmic, so perfect scaling is a straight diagonal.' });
    if (!L) return;
    L.slider('f', 'Share of each step that cannot be parallelized', 0, 30, 1, 10, function (v) { return v + '%'; });
    function sp(f, n) { return 1 / (f + (1 - f) / n); }
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), b = { x: 52, y: 22, w: w - 72 - 70, h: h - 76 }, f = s.f / 100, pts = [], k, n;
      var A = S.axes(ctx, b, { x0: 1, x1: 1024, y0: 1, y1: 1024, logx: true, logy: true, xt: [1, 4, 16, 64, 256, 1024], yt: [1, 4, 16, 64, 256, 1024], xf: function (v) { return S.comma(v); }, yf: function (v) { return v + '×'; }, yl: 'speedup', xl: 'number of GPUs' });
      S.path(ctx, [[A.X(1), A.Y(1)], [A.X(1024), A.Y(1024)]], t.mut, 1.5, [5, 4]);
      for (k = 0; k <= 100; k++) { n = Math.pow(2, k / 10); pts.push([A.X(n), A.Y(sp(f, n))]); }
      S.path(ctx, pts, t.c[0], 2.5);
      S.text(ctx, 'perfect', b.x + b.w + 8, A.Y(1024) + 4, { size: 11.5, col: t.ink });
      var endY = A.Y(sp(f, 1024)); if (endY - A.Y(1024) < 20) endY = A.Y(1024) + 20;
      S.text(ctx, 'actual', b.x + b.w + 8, endY, { size: 11.5, col: t.ink });
      if (f > 0) { S.path(ctx, [[b.x, A.Y(1 / f)], [b.x + b.w, A.Y(1 / f)]], t.bad, 1, [2, 4]); S.text(ctx, 'limit ' + S.num(1 / f, 1) + '×', b.x + 8, A.Y(1 / f) - 10, { size: 11.5, col: t.ink }); }
      S.dot(ctx, A.X(384), A.Y(sp(f, 384)), 5.5, t.c[0], t.panel);
      if (L.mouse && L.mouse.x >= b.x && L.mouse.x <= b.x + b.w) { var mn = Math.round(Math.pow(2, (L.mouse.x - b.x) / b.w * 10)); S.dot(ctx, A.X(mn), A.Y(sp(f, mn)), 4, t.ink, t.panel); S.tip(ctx, w, h, L.mouse.x, L.mouse.y, [mn + ' GPUs', S.num(sp(f, mn), 1) + '× speedup', Math.round(sp(f, mn) / mn * 100) + '% efficiency']); }
      L.kv([[S.num(sp(f, 384), 1) + '×', 'speedup at 384 GPUs'], [f > 0 ? S.num(1 / f, 1) + '×' : 'none', 'ceiling, however many GPUs'], [Math.round(sp(f, 384) / 384 * 100) + '%', 'of each GPU put to use']],
        f === 0 ? '<span class="ok">No serial part.</span> Every added GPU contributes fully. Real training never reaches this.' : 'With ' + s.f + '% of each step spent on work that cannot be shared, no number of GPUs gives more than ' + S.num(1 / f, 1) + '×. This is the playbook\'s example at 10%.');
    };
  })();
})();
