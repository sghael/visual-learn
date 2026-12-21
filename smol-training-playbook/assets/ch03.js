/* Chapter 3: attention lookup, 3D KV cache, head sharing, document masking, tied embeddings. */
(function () {
  'use strict';

  /* ---- attention in one picture ---- */
  (function () {
    var L = S.lab('attn', { title: 'One token gathers from the earlier ones', sim: true, height: 230, min: 440, caption: 'Hover or tap a word. The arcs show how strongly it attends to each earlier word. The weights are invented for illustration; a real model learns them, and has many heads that each learn a different pattern.' });
    if (!L) return;
    var W = ['The', 'animal', 'did', 'not', 'cross', 'the', 'street', 'because', 'it', 'was', 'tired'];
    var bonus = { 1: 2.2, 6: 1.1, 4: 0.5 }, sel = 8;
    function weights(i) {
      var w = [], sum = 0, j, v;
      for (j = 0; j < i; j++) {
        v = Math.exp(-(i - j) / 3) + (bonus[j] || 0) * (i === 8 || i === 10 ? 1 : 0.35);
        w.push(v); sum += v;
      }
      return w.map(function (x) { return x / sum; });
    }
    L.draw = function (ctx, w, h) {
      var t = S.t(), n = W.length, step = (w - 30) / n, base = h - 62, i;
      var nar = w < 520, fs = nar ? 11 : 13.5, pad = nar ? 7 : 12, cx = [], tot = 0, run = 8, q;
      ctx.font = S.font(fs, true);
      var tws = W.map(function (x) { var m = ctx.measureText(x).width + pad; tot += m; return m; });
      for (q = 0; q < n; q++) { cx.push(run + tws[q] / 2 + (w - 16 - tot) / n / 2); run += tws[q] + (w - 16 - tot) / n; }
      var X = function (k) { return nar ? cx[k] : 15 + step * (k + 0.5); };
      L.spots = W.map(function (x, k) { return [X(k), base + 17]; });
      if (L.mouse) { sel = 0; for (q = 1; q < n; q++) if (Math.abs(L.mouse.x - X(q)) < Math.abs(L.mouse.x - X(sel))) sel = q; }
      var wt = weights(sel);
      for (i = 0; i < sel; i++) {
        var x0 = X(i), x1 = X(sel), mid = (x0 + x1) / 2, rise = Math.min(base - 22, 26 + (x1 - x0) * 0.42);
        ctx.beginPath(); ctx.moveTo(x1, base); ctx.quadraticCurveTo(mid, base - rise * 1.7, x0, base);
        ctx.strokeStyle = S.rgba(t.c[0], 0.2 + wt[i] * 1.3 > 1 ? 1 : 0.2 + wt[i] * 1.3); ctx.lineWidth = 1 + wt[i] * 16; ctx.lineCap = 'round'; ctx.stroke();
      }
      for (i = 0; i < n; i++) {
        var on = i === sel, seen = i < sel;
        ctx.font = S.font(fs, on); var tw = ctx.measureText(W[i]).width + pad;
        S.rr(ctx, X(i) - tw / 2, base + 4, tw, 26, 7);
        ctx.fillStyle = on ? t.c[0] : t.soft; ctx.fill();
        S.text(ctx, W[i], X(i), base + 17, { align: 'center', size: fs, bold: on, col: on ? '#ffffff' : (i > sel ? t.mut : t.ink) });
        if (seen) S.text(ctx, Math.round(wt[i] * 100) + '%', X(i), base + 44, { align: 'center', size: 11, col: t.ink });
        else if (i > sel && !nar) S.text(ctx, 'hidden', X(i), base + 44, { align: 'center', size: 10 });
      }
      /* the weights again as text, since the first words can be scrolled out of view on a phone */
      L.out('<div>' + (sel === 0 ? 'The first token has nothing earlier to attend to.' : 'Query: <b>' + W[sel] + '</b>. It may read the ' + sel + ' earlier token' + (sel > 1 ? 's' : '') + ' and none of the later ones. That one-way rule is the <b>causal mask</b>.') + '</div><div class="weights">' + (sel ? 'Weights: ' + W.slice(0, sel).map(function (x, k) { return x + ' ' + Math.round(wt[k] * 100) + '%'; }).join(', ') + '.' : '') + '</div>');
    };
  })();

  /* ---- 3D KV cache ---- */
  (function () {
    var L = S.lab('kv3d', { title: 'The KV cache as a block of memory', tag: 'Interactive · 3D', height: 390, caption: 'The outline is the cache for plain multi-head attention; the solid block is the cache for the design you pick. Both released models use 8 key/value heads. The other designs are hypothetical variants of them. Sizes assume 16-bit numbers, as in the playbook. The context axis is drawn on a log scale, so trust the readout for totals.' });
    if (!L) return;
    L.seg('m', 'Model', [['8', 'Llama 3 8B'], ['70', 'Llama 3 70B']], '8')
      .seg('a', 'Attention', [['mha', 'MHA'], ['g8', 'GQA 8 (released)'], ['g4', 'GQA 4'], ['mla', 'MLA'], ['mqa', 'MQA']], 'g8')
      .slider('c', 'Context length', 11, 20, 1, 13, function (v) { return S.fmt(Math.pow(2, v), 0) + ' tokens'; });
    var sc = S.scene(L, { yaw: -0.65, pitch: 0.36, dist: 6.4, spin: 0.002 });
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), M = s.m === '8' ? { l: 32, hd: 32 } : { l: 80, hd: 64 }, d = 128;
      var kvh = { mha: M.hd, g8: 8, g4: 4, mla: 2.25, mqa: 1 }[s.a], seq = Math.pow(2, s.c);
      var bytes = 2 * 2 * seq * M.l * kvh * d, full = 2 * 2 * seq * M.l * M.hd * d;
      var X = 1.4 + 0.3 * (s.c - 11), Y = M.l * 0.05, Zm = M.hd * 0.05, Z = Math.max(0.04, kvh * 0.05);
      sc.begin(w, h);
      sc.box([0, 0, 0], [X, Y, Zm], t.mut, { wire: true });
      var n = M.l / 4, sh = Y / n, i;
      for (i = 0; i < n; i++) sc.box([0, -Y / 2 + sh * (i + 0.5), -Zm / 2 + Z / 2], [X, sh * 0.84, Z], t.c[0]);
      sc.flush(ctx); sc.hint(ctx);
      S.text(ctx, 'length: context, ' + S.fmt(seq, 0) + ' tokens', 14, 18, { size: 12, col: t.ink });
      S.text(ctx, 'height: ' + M.l + ' layers (one slab = 4)', 14, 36, { size: 12, col: t.ink });
      S.text(ctx, 'depth: ' + kvh + ' of ' + M.hd + ' key/value heads', 14, 54, { size: 12, col: t.ink });
      var gb = bytes / 1073741824;
      L.kv([[S.num(gb, gb < 10 ? 2 : 1) + ' GiB', 'cache for one sequence'], [S.num(full / bytes, 1) + '×', 'smaller than MHA'], [S.num(bytes / 80e7, bytes < 8e9 ? 2 : 0) + '%', 'of an 80 GB H100 GPU']],
        bytes > 80e9 ? '<span class="no">The cache alone no longer fits on one GPU,</span> before counting the model weights.' : (s.a === 'mla' ? 'MLA stores a compressed vector of 4.5 × head size per layer, the same footprint as 2.25 key/value heads.' : (s.a === 'g8' ? 'This is the configuration Meta released.' : (s.a === 'mha' ? 'Hypothetical: the playbook uses this version as its worked example. The released model shares keys and values.' : null))));
    };
    L.animate('Rotate');
  })();

  /* ---- head sharing ---- */
  (function () {
    var L = S.lab('heads', { title: 'Sharing keys and values between heads', tag: 'Playbook ablation', height: 250, caption: 'Top row: the 32 query heads of one layer. Bottom row: the key/value heads they read from. Results are from the playbook\'s 1B ablations; it reports them as loss curves and benchmark scores, summarized here in words.' });
    if (!L) return;
    L.seg('k', 'Key/value heads', [[1, '1'], [2, '2'], [4, '4'], [8, '8'], [16, '16'], [32, '32']], 8);
    var R = {
      1: ['MQA', '1.21B, 16 layers', '<span class="no">Clearly worse than multi-head attention.</span> One shared view of the context is too few.'],
      2: ['GQA, 16 query heads each', '1.21B, 16 layers', '<span class="no">Clearly worse than multi-head attention.</span>'],
      4: ['GQA, 8 query heads each', '1.22B, 16 layers', '<span class="ok">Matches multi-head attention</span> with one eighth of the cache.'],
      8: ['GQA, 4 query heads each', '1.24B, 16 layers', '<span class="ok">Matches multi-head attention</span> with one quarter of the cache.'],
      16: ['GQA, 2 query heads each', '1.22B, 15 layers', '<span class="ok">Matches multi-head attention</span> with half the cache.'],
      32: ['MHA', '1.20B, 14 layers', 'The reference. Every head has its own keys and values, so two layers had to be removed to stay at 1.2B parameters.']
    };
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), q = 32, k = s.k, per = q / k, m = 18, step = (w - 2 * m) / q, y0 = 62, y1 = h - 58, i;
      var QX = function (j) { return m + step * (j + 0.5); };
      var KX = function (g) { return (QX(g * per) + QX(g * per + per - 1)) / 2; };
      L.spots = []; for (i = 0; i < k; i++) L.spots.push([KX(i), y1]);
      var hg = L.mouse ? S.clamp(Math.floor((L.mouse.x - m) / step / per), 0, k - 1) : -1;
      S.text(ctx, 'query heads', m, 30, { size: 12 });
      S.text(ctx, 'key/value heads (what the cache stores)', m, h - 18, { size: 12 });
      for (i = 0; i < q; i++) {
        var g = Math.floor(i / per), on = g === hg;
        S.path(ctx, [[QX(i), y0 + 6], [KX(g), y1 - 9]], on ? t.c[0] : S.rgba(t.mut, 0.45), on ? 2 : 1);
      }
      for (i = 0; i < q; i++) S.dot(ctx, QX(i), y0, Math.min(6, step * 0.36), Math.floor(i / per) === hg ? t.c[0] : t.c[6]);
      for (i = 0; i < k; i++) {
        var bw = Math.max(8, Math.min(per * step - 6, 120));
        S.rr(ctx, KX(i) - bw / 2, y1 - 9, bw, 18, 5); ctx.fillStyle = i === hg ? t.c[0] : t.c[1]; ctx.fill();
      }
      var r = R[k];
      L.kv([[r[0], 'design'], [r[1], 'ablation model'], [k === 32 ? '1×' : '1/' + (32 / k), 'cache size vs MHA']], r[2]);
    };
  })();

  /* ---- document masking ---- */
  (function () {
    var L = S.lab('mask', { title: 'Attention masks for a packed sequence', height: 400, caption: 'A 16-token chunk holding three short documents. Each row is a token asking; each filled cell is an earlier token it is allowed to read. Hover or tap a row for details.' });
    if (!L) return;
    L.seg('mode', 'Mask', [['causal', 'Causal (standard)'], ['doc', 'Intra-document']], 'causal');
    var doc = [0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2], N = doc.length, names = ['recipe', 'Python file', 'news article'];
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), cs = Math.floor(Math.min((h - 64) / N, (w - 60) / N)), gx = Math.round((w - cs * N) / 2) + 10, gy = 46, i, j;
      var allowed = 0, cross = 0, hr = -1;
      L.spots = doc.map(function (x, k) { return [gx + cs / 2, gy + (k + 0.5) * cs]; });
      if (L.mouse) { var rr = Math.floor((L.mouse.y - gy) / cs); if (rr >= 0 && rr < N && L.mouse.x > gx - 20 && L.mouse.x < gx + cs * N) hr = rr; }
      S.text(ctx, 'token being read →', gx, 14, { size: 12 });
      ctx.save(); ctx.translate(gx - 26, gy + cs * N); ctx.rotate(-Math.PI / 2); S.text(ctx, '← token asking', 0, 0, { size: 12 }); ctx.restore();
      for (i = 0; i < N; i++) {
        ctx.fillStyle = t.c[doc[i]];
        S.rr(ctx, gx + i * cs + 1, gy - 12, cs - 2, 6, 2); ctx.fill();
        S.rr(ctx, gx - 12, gy + i * cs + 1, 6, cs - 2, 2); ctx.fill();
        for (j = 0; j < N; j++) {
          var same = doc[i] === doc[j], ok = j <= i && (s.mode === 'causal' || same);
          if (ok) { allowed++; if (!same) cross++; }
          ctx.fillStyle = !ok ? t.soft : same ? t.c[doc[i]] : S.rgba(t.mut, 0.55);
          S.rr(ctx, gx + j * cs + 1, gy + i * cs + 1, cs - 2, cs - 2, 3); ctx.fill();
        }
      }
      if (hr >= 0) {
        ctx.strokeStyle = t.ink; ctx.lineWidth = 2; ctx.strokeRect(gx, gy + hr * cs, cs * N, cs);
        var mine = 0, other = 0;
        for (j = 0; j <= hr; j++) { if (doc[j] === doc[hr]) mine++; else if (s.mode === 'causal') other++; }
        S.tip(ctx, w, h, L.mouse.x, L.mouse.y, ['Token ' + (hr + 1) + ' · ' + names[doc[hr]], 'reads ' + mine + ' token' + (mine > 1 ? 's' : '') + ' of its own document', other ? 'and ' + other + ' from unrelated documents' : 'and nothing from other documents']);
      }
      L.out('<div class="kv"><div><b>' + allowed + '</b><span>attention pairs computed</span></div><div><b>' + cross + '</b><span>pairs across unrelated documents</span></div></div>' +
        '<div class="legend"><span><i style="background:var(--s1)"></i>recipe</span><span><i style="background:var(--s2)"></i>Python file</span><span><i style="background:var(--s3)"></i>news article</span><span><i style="background:var(--muted);opacity:.55"></i>reads another document</span><span><i style="background:var(--soft);border:1px solid var(--line)"></i>blocked</span></div>');
    };
  })();

  /* ---- tied embeddings ---- */
  (function () {
    var L = S.lab('tied', { title: 'Tied embeddings: the three models compared', tag: 'Playbook ablation', height: 150, caption: 'Bar length is parameter count. The verdicts summarize the playbook\'s loss curves and benchmark scores.' });
    if (!L) return;
    L.draw = function (ctx, w, h) {
      var t = S.t();
      S.hbars(ctx, w, h, L, [
        { label: 'Tied, 16 layers', v: 1.2e9, val: '1.20B', col: t.c[0], hi: true, note: ['The baseline'] },
        { label: 'Untied, 16 layers', v: 1.46e9, val: '1.46B', col: t.c[1], note: ['Same depth, second embedding table', '260M more parameters'] },
        { label: 'Untied, 12 layers', v: 1.2e9, val: '1.20B', col: t.c[1], note: ['Four layers removed to pay for the second table'] }
      ], { left: 150, right: 70, max: 1.6e9 });
    };
    L.out('<table><tr><th>Model</th><th>Result</th></tr>' +
      '<tr><td>Tied, 16 layers</td><td><span class="ok">Baseline.</span> Comparable to the 1.46B model on every benchmark except WinoGrande, with 18% fewer parameters.</td></tr>' +
      '<tr><td>Untied, 16 layers</td><td>Comparable scores, for 260M extra parameters.</td></tr>' +
      '<tr><td>Untied, 12 layers</td><td><span class="no">Worse.</span> Higher loss and lower scores than both others.</td></tr></table>');
  })();
})();
