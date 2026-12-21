/* Chapter 5: MoE router, sparsity table, linear attention cost, architecture chooser, tokenizer metrics. */
(function () {
  'use strict';

  /* ---- router ---- */
  (function () {
    var L = S.lab('router', { title: 'A router sending tokens to experts', sim: true, height: 380, caption: 'Each square is one expert. Its fill shows the share of recent tokens it received; press Play to watch tokens arrive as moving dots. The expert counts are those of real models. The traffic is simulated: with balancing off, a rich-get-richer rule stands in for an untrained router collapsing.' });
    if (!L) return;
    var P = { mix: [8, 2, 0, 'Mixtral 8×7B'], qwen: [128, 8, 0, 'Qwen3'], ds: [256, 8, 1, 'DeepSeek-V3'], kimi: [384, 8, 1, 'Kimi K2'] };
    L.seg('p', 'Layout', [['mix', 'Mixtral'], ['qwen', 'Qwen3'], ['ds', 'DeepSeek-V3'], ['kimi', 'Kimi K2']], 'qwen')
      .toggle('bal', 'Load balancing', true);
    var cnt = [], key = '', toks = [], r = S.rng(7), last = 0;
    L.home = function () { key = ''; last = 0; r = S.rng(7); }; // Reset: refill the counts from the same starting point
    function pick(n, k, bal) {
      var out = [], i, tot, x, a;
      while (out.length < k) {
        if (bal) i = Math.floor(r() * n);
        else {
          tot = 0; for (a = 0; a < n; a++) tot += Math.pow(cnt[a] + 0.4, 1.7);
          x = r() * tot; i = 0;
          for (a = 0; a < n; a++) { x -= Math.pow(cnt[a] + 0.4, 1.7); if (x <= 0) { i = a; break; } }
        }
        if (out.indexOf(i) < 0) out.push(i);
      }
      return out;
    }
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), p = P[s.p], n = p[0], k = p[1], sh = p[2], i, j;
      var kk = s.p + s.bal;
      if (kk !== key) { key = kk; cnt = []; for (i = 0; i < n; i++) cnt.push(0); toks = [];
        /* warm up, so the resting figure already shows where traffic goes */
        for (j = 0; j < 240; j++) { for (i = 0; i < n; i++) cnt[i] *= 0.985; pick(n, k, s.bal).forEach(function (e) { cnt[e] += 1; }); }
      }
      var top = 74, gw = w - 40, gh = h - top - 18, shw = sh ? 54 : 0;
      var cols = Math.ceil(Math.sqrt(n * (gw - shw) / gh)), rows = Math.ceil(n / cols);
      var cs = Math.min((gw - shw) / cols, gh / rows), ox = 20 + shw + ((gw - shw) - cs * cols) / 2, oy = top + (gh - cs * rows) / 2;
      var C = function (e) { return [ox + (e % cols + 0.5) * cs, oy + (Math.floor(e / cols) + 0.5) * cs]; };
      /* advance */
      if (L.t - last > 0.09 || L.t < last) {
        last = L.t;
        for (i = 0; i < n; i++) cnt[i] *= 0.985;
        var ch = pick(n, k, s.bal);
        ch.forEach(function (e) { cnt[e] += 1; toks.push({ e: e, t0: L.t }); });
        if (toks.length > 160) toks.splice(0, toks.length - 160);
      }
      var mx = Math.max.apply(null, cnt.concat([1e-6])), sum = cnt.reduce(function (a, b) { return a + b; }, 0) || 1;
      /* router */
      var rx = w / 2, ry = 30;
      S.rr(ctx, rx - 46, ry - 14, 92, 28, 8); ctx.fillStyle = t.soft; ctx.fill(); ctx.strokeStyle = t.line; ctx.stroke();
      S.text(ctx, 'router', rx, ry, { align: 'center', size: 12.5, col: t.ink, bold: true });
      if (sh) {
        S.rr(ctx, 20, top + gh / 2 - 22, 40, 44, 6); ctx.fillStyle = t.c[2]; ctx.fill();
        S.text(ctx, 'shared', 40, top + gh / 2 + 34, { align: 'center', size: 11 });
      }
      var idle = 0, hov = -1;
      L.spots = cnt.map(function (x, k) { return C(k); }); L.spotCols = cols;
      for (i = 0; i < n; i++) {
        var c = C(i), g = Math.max(1, cs * 0.12), a = cnt[i] / mx;
        if (cnt[i] / sum < 0.2 / n) idle++;
        S.rr(ctx, c[0] - cs / 2 + g / 2, c[1] - cs / 2 + g / 2, cs - g, cs - g, Math.min(5, cs * 0.2));
        ctx.fillStyle = S.mix(t.soft, t.c[0], Math.pow(a, 0.7)); ctx.fill();
        if (L.mouse && Math.abs(L.mouse.x - c[0]) < cs / 2 && Math.abs(L.mouse.y - c[1]) < cs / 2) hov = i;
      }
      toks.forEach(function (tk) {
        var u = (L.t - tk.t0) / 0.7; if (u < 0 || u > 1) return;
        var c = C(tk.e), e = u * u * (3 - 2 * u);
        S.dot(ctx, S.lerp(rx, c[0], e), S.lerp(ry + 14, c[1], e), 3, t.c[1]);
      });
      if (hov >= 0) { var hc = C(hov); S.tip(ctx, w, h, hc[0], hc[1], ['Expert ' + (hov + 1), S.num(cnt[hov] / sum * 100, 1) + '% of recent traffic', 'an even share would be ' + S.num(100 / n, 1) + '%']); }
      var tot = n + sh, act = k + sh;
      L.kv([[tot + (sh ? ' (' + n + ' + 1 shared)' : ''), 'experts in ' + p[3]], [String(act), 'active per token'], [S.num(tot / act, 1) + '×', 'sparsity'], [Math.round(idle / n * 100) + '%', 'experts nearly idle']],
        s.bal ? '<span class="ok">Balanced.</span> Every expert receives traffic, so all the capacity is trained and every GPU has work.' : '<span class="no">Collapsed.</span> A handful of experts take almost every token. The rest hold parameters that never learn.');
    };
    L.animate('Play');
  })();

  /* ---- sparsity table ---- */
  (function () {
    var L = S.lab('sparsity', { title: 'Sparsity of released MoE models', tag: 'Playbook data', height: 500, caption: 'Total experts divided by experts active per token, shared experts included. Hover or tap a row for the counts.' });
    if (!L) return;
    var D = [['Mixtral 8×7B', 4, '8 total, 2 active'], ['Grok-1', 4, '8 total, 2 active'], ['Grok-2', 4, '8 total, 2 active'], ['OLMoE-1B-7B', 8, '64 total, 8 active'], ['gpt-oss 20b', 8, '32 total, 4 active'], ['Step-3', 12.25, '48 routed + 1 shared, 4 active'], ['GLM-4.5-Air', 14.3, '128 routed + 1 shared, 9 active'], ['Qwen3-30B-A3B', 16, '128 total, 8 active'], ['Qwen3-235B-A22B', 16, '128 total, 8 active'], ['GLM-4.5', 17.8, '160 routed + 1 shared, 9 active'], ['DeepSeek-V2', 20.25, '160 routed + 2 shared, 8 active'], ['DeepSeek-V3', 28.6, '256 routed + 1 shared, 9 active'], ['gpt-oss 120b', 32, '128 total, 4 active'], ['Kimi K2', 42.8, '384 routed + 1 shared, 9 active'], ['Qwen3-Next-80B-A3B', 46.6, '512 routed + 1 shared, 11 active']];
    L.draw = function (ctx, w, h) {
      var t = S.t();
      S.hbars(ctx, w, h, L, D.map(function (d) { return { label: d[0], v: d[1], val: S.num(d[1], 2) + '×', col: t.c[0], note: [d[2]] }; }), { left: w < 520 ? 148 : 170, right: w < 520 ? 50 : 60, max: 50 });
    };
  })();

  /* ---- linear attention cost ---- */
  (function () {
    var L = S.lab('linear', { title: 'Where linear attention starts to win', tag: 'Computed from the formula', height: 330, caption: 'Operation counts for generating T tokens, from the two formulas only: T² × d for standard attention and T × d² for the running-state form. Real speed also depends on constants, hardware and implementation, which this ignores. Both axes are logarithmic.' });
    if (!L) return;
    L.slider('d', 'Vector width d', 6, 13, 1, 10, function (v) { return S.comma(Math.pow(2, v)); });
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), b = { x: 52, y: 30, w: w - 76, h: h - 84 }, d = Math.pow(2, s.d), i;
      var A = S.axes(ctx, b, { x0: 16, x1: 1048576, y0: 1e5, y1: 1e16, logx: true, logy: true, xt: [16, 256, 4096, 65536, 1048576], xf: function (v) { return S.fmt(v, 0); }, yt: [1e6, 1e9, 1e12, 1e15], yf: function (v) { return '10^' + Math.round(Math.log10(v)); }, xl: 'tokens generated (T)', yl: 'operations' });
      var f = [function (T) { return T * T * d; }, function (T) { return T * d * d; }], cols = [t.c[0], t.c[1]];
      f.forEach(function (fn, si) {
        var pts = [];
        for (i = 0; i <= 60; i++) { var T = 16 * Math.pow(65536, i / 60); pts.push([A.X(T), A.Y(S.clamp(fn(T), 1e5, 1e16))]); }
        S.path(ctx, pts, cols[si], 2.5);
      });
      S.path(ctx, [[A.X(d), b.y], [A.X(d), b.y + b.h]], t.mut, 1, [3, 4]);
      S.text(ctx, 'T = d', A.X(d) + 6, b.y + 10, { size: 11.5, col: t.ink });
      if (L.mouse && L.mouse.x >= b.x && L.mouse.x <= b.x + b.w) {
        var Tm = 16 * Math.pow(65536, (L.mouse.x - b.x) / b.w);
        S.path(ctx, [[L.mouse.x, b.y], [L.mouse.x, b.y + b.h]], t.mut, 1);
        f.forEach(function (fn, si) { S.dot(ctx, L.mouse.x, A.Y(S.clamp(fn(Tm), 1e5, 1e16)), 4.5, cols[si], t.panel); });
        S.tip(ctx, w, h, L.mouse.x, L.mouse.y, [S.comma(Math.round(Tm)) + ' tokens', 'standard: ' + S.fmt(f[0](Tm), 1), 'linear: ' + S.fmt(f[1](Tm), 1), Tm > d ? 'linear is ' + S.num(Tm / d, 1) + '× fewer' : 'standard is ' + S.num(d / Tm, 1) + '× fewer']);
      }
      L.out('<div class="legend"><span><i style="background:var(--s1)"></i>standard attention, T² × d</span><span><i style="background:var(--s2)"></i>linear attention, T × d²</span></div>' +
        '<div class="kv" style="margin-top:8px"><div><b>' + S.comma(d) + ' tokens</b><span>where the two costs are equal</span></div><div><b>' + S.num(131072 / d, 0) + '×</b><span>fewer operations at 128k tokens</span></div></div>');
    };
  })();

  /* ---- chooser ---- */
  (function () {
    var L = S.lab('choose', { title: 'Which architecture family?', canvas: false, caption: 'A simplified reading of the playbook\'s decision tree. It is a starting point for discussion, not a rule.' });
    if (!L) return;
    L.seg('mem', 'Where will it run?', [['edge', 'Phone or laptop'], ['srv', 'Servers']], 'edge')
      .seg('exp', 'Team experience', [['dense', 'Dense only'], ['moe', 'Has trained MoE']], 'dense')
      .seg('time', 'Timeline', [['short', 'About 3 months'], ['long', 'Room to explore']], 'short')
      .toggle('ctx', 'Very long context is the main goal', false);
    var box = S.el('div'); L.stage.appendChild(box);
    L.update = function (s) {
      var pick, why;
      if (s.mem === 'edge') { pick = 'Dense'; why = 'Memory is the limit on a device. An MoE must load every expert even though each token uses a few, so its total size, not its active size, has to fit.'; }
      else if (s.ctx && s.time === 'long') { pick = 'Hybrid'; why = 'Linear-cost layers make very long contexts cheaper. Expect fewer proven recipes and thinner tool support, so plan time for exploration.'; }
      else if (s.exp === 'moe' || s.time === 'long') { pick = 'Mixture of experts'; why = 'With memory available, MoE gives the best quality per unit of compute. Budget for load balancing, expert placement across GPUs and heavier communication between them.'; }
      else { pick = 'Dense'; why = 'With a short timeline and no MoE experience, the stable, well-supported option is the safer one. Revisit MoE when there is time to build the tooling.'; }
      var smol = s.mem === 'edge' && s.exp === 'dense' && s.time === 'short';
      box.innerHTML = '<div class="result"><h5>' + pick + '</h5><p>' + why + '</p>' + (smol ? '<p><span class="pill">SmolLM3</span> These are SmolLM3\'s answers: on-device target, about three months, a team that had mostly trained dense models. Dense models could also reach its 128k context target.</p>' : '') + '</div>';
    };
    L.render();
  })();

  /* ---- tokenizer metrics ---- */
  (function () {
    var L = S.lab('tok', { title: 'Four tokenizers on seven languages', tag: 'Playbook data', height: 360, caption: 'Measured by the playbook on 100 Wikipedia articles per language. Lower is better for both metrics. Hover or tap a group for exact values.' });
    if (!L) return;
    var N = ['Llama 3', 'Gemma 3', 'Mistral Small', 'Qwen3'];
    var D = [
      ['English', [1.482, 1.413, 1.591, 1.544], [0.322, 0.260, 0.368, 0.328]],
      ['Chinese', [1.602, 1.471, 1.782, 1.454], [0.426, 0.331, 0.471, 0.307]],
      ['French', [1.728, 1.563, 1.686, 1.749], [0.482, 0.399, 0.465, 0.478]],
      ['Spanish', [1.721, 1.586, 1.703, 1.758], [0.463, 0.407, 0.457, 0.469]],
      ['Portuguese', [1.865, 1.905, 2.014, 2.064], [0.492, 0.461, 0.496, 0.501]],
      ['Italian', [1.812, 1.696, 1.816, 1.883], [0.541, 0.484, 0.534, 0.549]],
      ['Arabic', [2.350, 2.254, 2.149, 2.255], [0.718, 0.701, 0.660, 0.660]]
    ];
    L.seg('m', 'Metric', [['f', 'Fertility (tokens per word)'], ['p', 'Words split (%)']], 'f');
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), pc = s.m === 'p', b = { x: 44, y: 30, w: w - 60, h: h - 84 };
      var A = S.axes(ctx, b, { x0: 0, x1: 7, y0: 0, y1: pc ? 80 : 2.5, xt: [], yt: pc ? [0, 20, 40, 60, 80] : [0, 0.5, 1, 1.5, 2, 2.5], yf: function (v) { return pc ? v + '%' : S.num(v, 1); }, yl: pc ? 'words split into two or more tokens' : 'tokens per word' });
      var gw = b.w / 7, bw = Math.min(22, (gw - 10) / 4 - 2), hg = -1;
      if (L.mouse && L.mouse.x >= b.x && L.mouse.x < b.x + b.w) hg = Math.floor((L.mouse.x - b.x) / gw);
      L.spots = D.map(function (d, g) { return [b.x + gw * (g + 0.5), b.y + b.h / 2]; });
      D.forEach(function (d, g) {
        var x0 = b.x + gw * g + (gw - 4 * (bw + 2)) / 2;
        if (g === hg) { ctx.fillStyle = S.rgba(t.ink, 0.05); ctx.fillRect(b.x + gw * g, b.y, gw, b.h); }
        var vals = pc ? d[2].map(function (v) { return v * 100; }) : d[1], best = Math.min.apply(null, vals);
        vals.forEach(function (v, i) {
          var y = A.Y(v);
          ctx.beginPath();
          if (ctx.roundRect) ctx.roundRect(x0 + i * (bw + 2), y, bw, b.y + b.h - y, [3, 3, 0, 0]); else ctx.rect(x0 + i * (bw + 2), y, bw, b.y + b.h - y);
          ctx.fillStyle = t.c[i]; ctx.fill();
          if (v === best) { var mx = x0 + i * (bw + 2) + bw / 2; ctx.beginPath(); ctx.moveTo(mx - 4, y - 10); ctx.lineTo(mx + 4, y - 10); ctx.lineTo(mx, y - 4); ctx.closePath(); ctx.fillStyle = t.ink; ctx.fill(); }
        });
        S.text(ctx, w < 520 ? d[0].slice(0, 2) : d[0], b.x + gw * (g + 0.5), b.y + b.h + 14, { align: 'center', size: 11.5, col: t.ink });
      });
      if (hg >= 0) {
        var d = D[hg];
        S.tip(ctx, w, h, L.mouse.x, L.mouse.y, [d[0]].concat(N.map(function (nm, i) { return nm + ': ' + (pc ? S.num(d[2][i] * 100, 1) + '%' : S.num(d[1][i], 2)); })));
      }
      L.out('<div class="legend">' + N.map(function (nm, i) { return '<span><i style="background:var(--s' + (i + 1) + ')"></i>' + nm + '</span>'; }).join('') + '<span>▾ best in each language</span></div>');
    };
  })();
})();
