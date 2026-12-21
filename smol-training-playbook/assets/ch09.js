/* Chapter 9: avg@k noise, chat template, SFT mixture, packing, length penalty, multi-stage results. */
(function () {
  'use strict';

  /* ---- avg@k ---- */
  (function () {
    var L = S.lab('avgk', { title: 'How much can a score move by chance?', tag: 'Computed from a simple model', height: 230, caption: 'Model: every attempt at every problem succeeds independently with the same probability. Real benchmarks are messier, because problems differ in difficulty, so read the widths as a guide. The band is two standard errors either side of the true score.' });
    if (!L) return;
    L.seg('n', 'Problems', [[30, '30 (AIME25)'], [198, '198 (GPQA)'], [541, '541 (IFEval)'], [6500, '6,500 (RULER)']], 30)
      .slider('k', 'Samples per problem (k)', 1, 64, 1, 1, function (v) { return 'avg@' + v; })
      .slider('p', 'True accuracy', 5, 95, 5, 40, function (v) { return v + '%'; });
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), b = { x: 24, y: 70, w: w - 48, h: 40 }, p = s.p / 100, se = Math.sqrt(p * (1 - p) / (s.n * s.k)) * 100;
      var X = function (v) { return b.x + b.w * v / 100; }, lo = Math.max(0, s.p - 2 * se), hi = Math.min(100, s.p + 2 * se), v;
      ctx.fillStyle = t.soft; S.rr(ctx, b.x, b.y, b.w, b.h, 6); ctx.fill();
      ctx.fillStyle = S.rgba(t.c[0], 0.45); S.rr(ctx, X(lo), b.y, Math.max(2, X(hi) - X(lo)), b.h, 4); ctx.fill();
      S.path(ctx, [[X(s.p), b.y - 8], [X(s.p), b.y + b.h + 8]], t.ink, 2);
      S.text(ctx, 'true accuracy ' + s.p + '%', X(s.p), b.y - 20, { size: 12, col: t.ink, align: s.p > 80 ? 'right' : (s.p < 20 ? 'left' : 'center') });
      for (v = 0; v <= 100; v += 20) { S.path(ctx, [[X(v), b.y + b.h + 4], [X(v), b.y + b.h + 9]], t.mut, 1); S.text(ctx, v + '%', X(v), b.y + b.h + 22, { size: 11, align: v === 0 ? 'left' : (v === 100 ? 'right' : 'center') }); }
      S.text(ctx, 'measured score will usually land in the shaded band', b.x, b.y + b.h + 48, { size: 12 });
      if (L.mouse && L.mouse.y > b.y - 10 && L.mouse.y < b.y + b.h + 10) S.tip(ctx, w, h, L.mouse.x, L.mouse.y, ['Band: ' + S.num(lo, 1) + '% to ' + S.num(hi, 1) + '%', s.n * s.k + ' graded answers']);
      L.kv([['±' + S.num(2 * se, 1) + ' pts', 'chance variation'], [S.comma(s.n * s.k), 'answers graded']],
        2 * se > 5 ? '<span class="no">Too noisy to rank models.</span> A real 3-point improvement would be invisible.' : (2 * se > 2 ? '<span class="meh">Usable for large differences only.</span>' : '<span class="ok">Tight enough to compare checkpoints.</span>'));
    };
  })();

  /* ---- chat template ---- */
  (function () {
    var L = S.lab('tpl', { title: 'What the model actually reads', tag: 'Playbook example', canvas: false, caption: 'The conversation is the playbook\'s own example. In thinking mode, the reasoning text is abbreviated here.' });
    if (!L) return;
    L.seg('mode', 'Reasoning mode', [['/no_think', '/no_think'], ['/think', '/think']], '/no_think')
      .seg('sys', 'Custom instructions', [['persona', 'A persona'], ['none', 'None given'], ['bug', 'The bug']], 'persona')
      .toggle('mask', 'Show the loss mask', false);
    var sp = function (x) { return '<span class="sp">' + x + '</span>'; };
    L.update = function (s) {
      var m = s.mask, U = function (x) { return m ? '<span class="um">' + x + '</span>' : x; }, A = function (x) { return m ? '<span class="mk">' + x + '</span>' : x; };
      var inst = s.sys === 'persona' ? 'You are a vampire technologist' : '<span class="' + (s.sys === 'bug' ? 'hot' : '') + '">You are a helpful AI assistant named SmolLM, trained by Hugging Face.</span>';
      var reply = s.sys === 'none' ? 'Of course! Let\'s start with the basics. […]' : 'Of course, even as a vampire, technology can be a bit of a challenge sometimes […]';
      var think = s.mode === '/think' ? '\n[…step-by-step reasoning, often thousands of tokens…]\n' : '\n\n';
      var html = '<pre class="tpl">' +
        U(sp('&lt;|im_start|&gt;') + 'system\n## Metadata\n\nKnowledge Cutoff Date: June 2025\nToday Date: 28 October 2025\nReasoning Mode: ' + s.mode + '\n\n## Custom Instructions\n\n' + inst + '\n\n' +
          sp('&lt;|im_start|&gt;') + 'user\nI\'m trying to set up my iPhone, can you help?' + sp('&lt;|im_end|&gt;') + '\n' + sp('&lt;|im_start|&gt;') + 'assistant\n') +
        A(sp('&lt;think&gt;') + think + sp('&lt;/think&gt;') + '\n' + reply + sp('&lt;|im_end|&gt;')) + '</pre>';
      var msg = s.sys === 'bug' ? '<span class="no">Training sample with the bug.</span> The data said "vampire technologist", but the field arrived empty, so the default prompt (highlighted) was written instead. The reply is still in character. The model learns that personas appear regardless of what the system message says.'
        : (s.sys === 'none' ? 'With no custom instructions, the template inserts SmolLM3\'s default system prompt.' : '<span class="ok">Correct sample.</span> The persona in the system message matches the reply.');
      if (m) msg += '<br>Shaded text contributes to the loss. Faded text is context only: the model reads it but is not trained to produce it.';
      if (L.stage.innerHTML !== html) L.stage.innerHTML = html;
      L.out('<div class="verdict">' + msg + '</div>');
    };
    L.render();
  })();

  /* ---- SFT mixture ---- */
  (function () {
    var L = S.lab('sftmix', { title: 'Examples are not tokens', tag: 'Playbook data', height: 360, caption: 'Each dataset\'s share of the baseline mixture, counted two ways. Reasoning examples are long, so a handful of them can dominate what the model is actually trained on.' });
    if (!L) return;
    var D = [['Everyday Conversations', '/no_think', 2.3, 0.8, 2260, 260.2], ['SystemChats 30k', '/no_think', 35.2, 28.2, 33997, 631.9], ['Tulu 3 Personas IF', '/no_think', 31.0, 17.5, 29970, 444.5],
      ['Everyday Conversations', '/think', 2.1, 4.1, 2057, 1522.4], ['SystemChats 30k', '/think', 28.4, 38.6, 27436, 1070.8], ['s1k-1.1', '/think', 0.9, 10.8, 835, 8859.3]];
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), left = w < 520 ? 16 : 190, top = 34, rh = (h - top - 34) / D.length, right = w - 50, hov = -1, mx = 40;
      S.dot(ctx, left + 6, 16, 5, t.c[0]); S.text(ctx, '% of examples', left + 16, 16, { size: 11.5 });
      S.dot(ctx, left + 116, 16, 5, t.c[1]); S.text(ctx, '% of tokens', left + 126, 16, { size: 11.5 });
      L.spots = D.map(function (d, i) { return [left, top + (i + 0.5) * rh]; });
      D.forEach(function (d, i) {
        var y = top + i * rh, bh = Math.min(13, (rh - 22) / 2), by = w < 520 ? y + 18 : y + (rh - bh * 2 - 2) / 2;
        if (L.mouse && L.mouse.y >= y && L.mouse.y < y + rh) hov = i;
        if (w < 520) S.text(ctx, d[0] + ' · ' + d[1], left, y + 8, { size: 11.5, col: t.ink });
        else { S.text(ctx, d[0], left - 12, y + rh / 2 - 8, { size: 12.5, col: t.ink, align: 'right' }); S.text(ctx, d[1], left - 12, y + rh / 2 + 8, { size: 11, align: 'right' }); }
        [2, 3].forEach(function (c, k) {
          var bw = (right - left) * d[c] / mx;
          S.rr(ctx, left, by + k * (bh + 2), Math.max(2, bw), bh, 3); ctx.fillStyle = t.c[k]; ctx.fill();
          S.text(ctx, d[c] + '%', left + bw + 6, by + k * (bh + 2) + bh / 2, { size: 11, col: t.ink });
        });
      });
      if (hov >= 0) { var d = D[hov]; S.tip(ctx, w, h, L.mouse.x, L.mouse.y, [d[0] + ' (' + d[1] + ')', S.comma(d[4]) + ' examples', S.comma(d[5]) + ' tokens per example on average']); }
      L.out('<div class="verdict">s1k-1.1 is 0.9% of the examples and 10.8% of the tokens: its 835 examples average 8,859 tokens each. Counted by tokens, the <code>/think</code> half of the mixture is 53.5%; counted by examples it is 31.4%.</div>');
    };
  })();

  /* ---- packing ---- */
  (function () {
    var L = S.lab('pack', { title: 'Padding versus packing', sim: true, height: 380, caption: 'Forty invented sequence lengths, placed with a "best-fit decreasing" rule like the one TRL uses. The saving depends on how lengths are distributed; the playbook\'s measured figure for its own data is 3 to 5 times higher throughput.' });
    if (!L) return;
    L.toggle('pack', 'Pack sequences', false).slider('max', 'Slot length', 2048, 8192, 1024, 4096, function (v) { return S.comma(v) + ' tokens'; });
    var r = S.rng(3), LEN = [], i;
    for (i = 0; i < 40; i++) LEN.push(Math.round(S.clamp(Math.exp(5.6 + S.gauss(r) * 0.9 + (r() < 0.15 ? 1.6 : 0)), 60, 2048)));
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), bins = [], used = 0;
      if (s.pack) {
        LEN.map(function (v, i) { return [v, i]; }).sort(function (a, b) { return b[0] - a[0]; }).forEach(function (q) {
          var best = -1, room = 1e9;
          bins.forEach(function (b, j) { var left = s.max - b.sum - q[0]; if (left >= 0 && left < room) { room = left; best = j; } });
          if (best < 0) { bins.push({ sum: 0, it: [] }); best = bins.length - 1; }
          bins[best].it.push(q); bins[best].sum += q[0];
        });
      } else LEN.forEach(function (v, i) { bins.push({ sum: v, it: [[v, i]] }); });
      LEN.forEach(function (v) { used += v; });
      var x0 = 16, bw = w - 32, top = 26, rh = Math.min(22, (h - top - 12) / 40), hov = null;
      S.text(ctx, 'each row is one slot in a batch; gray is padding', x0, 12, { size: 11.5 });
      L.spots = [];
      bins.forEach(function (b, j) {
        var y = top + j * (s.pack ? Math.min(22, rh * 2.4) : rh), hh = (s.pack ? Math.min(22, rh * 2.4) : rh) - 2, x = x0;
        ctx.fillStyle = t.soft; ctx.fillRect(x0, y, bw, hh);
        b.it.forEach(function (q) {
          var sw = bw * q[0] / s.max;
          L.spots.push([x + sw / 2, y + hh / 2]);
          ctx.fillStyle = q[1] % 2 ? t.c[0] : S.mix(t.c[0], t.panel, 0.3); ctx.fillRect(x, y, Math.max(1, sw - 1), hh);
          if (L.mouse && L.mouse.x >= x && L.mouse.x < x + sw && L.mouse.y >= y && L.mouse.y < y + hh + 2) hov = q;
          x += sw;
        });
      });
      if (hov) S.tip(ctx, w, h, L.mouse.x, L.mouse.y, ['Sequence ' + (hov[1] + 1), S.comma(hov[0]) + ' tokens']);
      var tot = bins.length * s.max, pad = 1 - used / tot;
      L.kv([[bins.length, 'slots needed'], [Math.round(pad * 100) + '%', 'of computed tokens are padding'], [S.num(40 / bins.length, 1) + '×', 'sequences per slot']],
        s.pack ? '<span class="ok">Packed.</span> The same 40 sequences fit in ' + bins.length + ' slots. Fewer slots also means fewer optimizer steps per epoch.' : '<span class="no">Unpacked.</span> Every sequence gets its own slot, and most of each slot is filler.');
    };
  })();

  /* ---- length penalty ---- */
  (function () {
    var L = S.lab('lenpen', { title: 'The overlong-completion penalty', tag: 'Computed from the formula', height: 290, caption: 'The penalty is added to the reward for a correct or incorrect answer. Up to the soft limit it is zero; inside the buffer it falls in a straight line; past the hard limit it is −1.' });
    if (!L) return;
    L.slider('max', 'Hard limit (L_max)', 1536, 4096, 512, 3072, function (v) { return S.comma(v) + ' tokens'; })
      .slider('cache', 'Buffer (L_cache)', 128, 1024, 128, 512, function (v) { return S.comma(v) + ' tokens'; });
    function R(y, s) { var soft = s.max - s.cache; return y <= soft ? 0 : (y <= s.max ? (soft - y) / s.cache : -1); }
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), b = { x: 50, y: 24, w: w - 70, h: h - 78 }, soft = s.max - s.cache;
      var A = S.axes(ctx, b, { x0: 0, x1: 5000, y0: -1.15, y1: 0.25, xt: [0, 1000, 2000, 3000, 4000, 5000], xf: function (v) { return v ? v / 1000 + 'k' : '0'; }, yt: [-1, -0.5, 0], yl: 'penalty added to the reward', xl: 'length of the answer, tokens' });
      ctx.fillStyle = S.rgba(t.warn, 0.12); ctx.fillRect(A.X(soft), b.y, A.X(s.max) - A.X(soft), b.h);
      S.text(ctx, 'buffer', (A.X(soft) + A.X(s.max)) / 2, b.y + 10, { size: 11, align: 'center' });
      S.path(ctx, [[A.X(0), A.Y(0)], [A.X(soft), A.Y(0)], [A.X(s.max), A.Y(-1)], [A.X(5000), A.Y(-1)]], t.c[0], 2.5);
      S.dot(ctx, A.X(soft), A.Y(0), 4.5, t.c[0], t.panel); S.dot(ctx, A.X(s.max), A.Y(-1), 4.5, t.c[0], t.panel);
      if (L.mouse && L.mouse.x >= b.x && L.mouse.x <= b.x + b.w) {
        var y = Math.round((L.mouse.x - b.x) / b.w * 5000), v = R(y, s);
        S.dot(ctx, A.X(y), A.Y(v), 4, t.ink, t.panel);
        S.tip(ctx, w, h, L.mouse.x, L.mouse.y, [S.comma(y) + ' tokens', 'penalty ' + S.num(v, 2)]);
      }
      L.kv([[S.comma(soft), 'tokens allowed free of penalty'], [S.comma(s.max), 'tokens: full penalty beyond']],
        s.max >= 2560 && s.max <= 3072 ? '<span class="ok">Inside the range the playbook found best,</span> 2.5k to 3k tokens: answers stay short and scores still improve.' : (s.max < 2560 ? '<span class="meh">Tighter than the playbook\'s best range.</span> A stricter limit constrains length more and also lowers the average reward.' : '<span class="meh">Looser than the playbook\'s best range.</span> Longer answers are tolerated.'));
    };
  })();

  /* ---- multi-stage results ---- */
  (function () {
    var L = S.lab('stages', { title: 'What each stage added', tag: 'Published results quoted in the playbook', height: 340, min: 430, caption: 'Scores are percentages reported by the Phi-4-Mini-Reasoning paper and the Qwen3 technical report, as quoted in the playbook. Hover or tap a point for its value.' });
    if (!L) return;
    L.seg('m', 'Model', [['phi', 'Phi-4-Mini-Reasoning'], ['qwen', 'Qwen3 (small models)']], 'phi');
    var DATA = {
      phi: { st: ['Base', '+ distill\nmid-training', '+ distill\nfine-tuning', '+ rollout\nDPO', '+ RL'], se: [['AIME24', [10, 30, 43.3, 50, 57.5]], ['MATH-500', [71.8, 82.9, 89.3, 93.6, 94.6]], ['GPQA Diamond', [36.9, 42.6, 48.3, 49, 52]]] },
      qwen: { st: ['Off-policy\ndistillation', '+ reinforcement\nlearning', '+ on-policy\ndistillation'], se: [['AIME24', [55, 67.6, 74.4]], ['AIME25', [42.8, 55.5, 65.5]], ['MATH500', [92.4, 94.8, 97]], ['LiveCodeBench v5', [42, 52.9, 60.3]], ['MMLU-Redux', [86.4, 86.9, 88.3]], ['GPQA Diamond', [55.6, 61.3, 63.3]]] }
    };
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), d = DATA[s.m], n = d.st.length, lab = w < 520 ? 96 : 132, b = { x: 44, y: 18, w: w - 44 - lab, h: h - 84 };
      L.spots = [];
      if (s.m === 'qwen') {
        /* RL and on-policy distillation are alternatives from the same start, so no line joins them. */
        var left = w < 520 ? 16 : 140, right = w - 20, top = 44, rh = (h - top - 40) / d.se.length, cols = [t.mut, t.c[1], t.c[0]], nm = ['start: off-policy distillation', 'then RL', 'then on-policy distillation'], hq = null, bq = 14;
        var X = function (v) { return left + (right - left) * (v - 30) / 70; };
        var lx = 16; nm.forEach(function (q, k) { S.dot(ctx, lx + 5, 16, 5, cols[k]); S.text(ctx, w < 520 ? q.replace('off-policy distillation', 'off-policy').replace('on-policy distillation', 'on-policy') : q, lx + 14, 16, { size: 11.5 }); lx += (w < 520 ? [112, 68, 0] : [200, 84, 0])[k]; });
        [40, 60, 80, 100].forEach(function (v) { S.path(ctx, [[X(v), top], [X(v), h - 34]], t.line, 1); S.text(ctx, v + '%', X(v), h - 22, { size: 11, align: 'center' }); });
        d.se.forEach(function (se, i) {
          var y = top + i * rh + rh / 2 + (w < 520 ? 6 : 0);
          S.text(ctx, se[0], w < 520 ? left : left - 12, w < 520 ? y - 15 : y, { size: 12, col: t.ink, align: w < 520 ? 'left' : 'right' });
          S.path(ctx, [[X(se[1][0]), y], [X(se[1][2]), y]], t.line, 3);
          se[1].forEach(function (v, k) { L.spots.push([X(v), y]); S.dot(ctx, X(v), y, 5.5, cols[k], t.panel); if (L.mouse) { var dd = Math.hypot(L.mouse.x - X(v), L.mouse.y - y); if (dd < bq) { bq = dd; hq = [se[0], nm[k], v + '%']; } } });
        });
        if (hq) S.tip(ctx, w, h, L.mouse.x, L.mouse.y, hq);
        L.kv([['17,920', 'GPU hours for the RL stage'], ['1,800', 'GPU hours for on-policy distillation']], 'Both methods start from the same distilled model. On-policy distillation scored higher than RL on all six benchmarks at about a tenth of the compute. It needs a stronger teacher model to exist, which RL does not.');
        return;
      }
      var A = S.axes(ctx, b, { x0: -0.2, x1: n - 0.8, y0: 0, y1: 100, xt: [], yt: [0, 25, 50, 75, 100], yl: 'score, %' });
      var SH = ['Base', 'mid-train', 'fine-tune', 'DPO', 'RL'];
      d.st.forEach(function (name, i) { (w < 520 ? [SH[i]] : name.split('\n')).forEach(function (ln, k) { S.text(ctx, ln, A.X(i), b.y + b.h + 14 + k * 14, { size: w < 520 ? 10 : 11.5, align: 'center' }); }); });
      var ends = [], hov = null, best = 16;
      d.se.forEach(function (se, k) {
        var pts = se[1].map(function (v, i) { return [A.X(i), A.Y(v)]; });
        S.path(ctx, pts, t.c[k], 2);
        pts.forEach(function (p, i) { L.spots.push(p); S.dot(ctx, p[0], p[1], 4, t.c[k], t.panel); if (L.mouse) { var dd = Math.hypot(L.mouse.x - p[0], L.mouse.y - p[1]); if (dd < best) { best = dd; hov = [se[0], d.st[i].replace('\n', ' '), se[1][i]]; } } });
        ends.push({ y: pts[n - 1][1], k: k, name: se[0], v: se[1][n - 1] });
      });
      ends.sort(function (a, c) { return a.y - c.y; });
      var i; for (i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 15) ends[i].y = ends[i - 1].y + 15;
      ends.forEach(function (e) { S.dot(ctx, b.x + b.w + 12, e.y, 4, t.c[e.k]); S.text(ctx, w < 520 ? e.name.replace('LiveCodeBench', 'LCB').replace(' Diamond', '') : e.name, b.x + b.w + 21, e.y, { size: 11.5, col: t.ink }); });
      if (hov) S.tip(ctx, w, h, L.mouse.x, L.mouse.y, [hov[0], hov[1], hov[2] + '%']);
      if (s.m === 'phi') L.kv([['10 → 57.5', 'AIME24 from base to final'], ['4', 'stages after the base model']], 'Each stage adds to the last. The largest single jump on AIME24 comes from mid-training on distilled reasoning data, before any fine-tuning.');
      else L.kv([['17,920', 'GPU hours for the RL stage'], ['1,800', 'GPU hours for on-policy distillation']], 'On-policy distillation scored higher than RL on all six benchmarks at about a tenth of the compute. It needs a stronger teacher model to exist, which RL does not.');
    };
  })();
})();
