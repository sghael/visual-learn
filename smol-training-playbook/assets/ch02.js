/* Chapter 2: parameter calculator, evaluation formats, signal-vs-noise, compute budget. */
(function () {
  'use strict';

  /* ---- parameter calculator ---- */
  (function () {
    var L = S.lab('params', { title: 'Where do the parameters go?', height: 250, caption: 'Llama-style accounting with 32 attention heads and no bias terms. The default is the playbook\'s 1B ablation baseline (hidden 2048, 16 layers, 8 key/value heads, FFN 8192, vocabulary 128,256, tied embeddings).' });
    if (!L) return;
    L.slider('h', 'Hidden size', 512, 4096, 256, 2048, function (v) { return v; })
      .slider('n', 'Layers', 4, 40, 1, 16, function (v) { return v; })
      .slider('m', 'FFN width', 2, 6, 0.5, 4, function (v) { return v + '× hidden'; })
      .seg('kv', 'Key/value heads', [[1, '1'], [2, '2'], [4, '4'], [8, '8'], [16, '16'], [32, '32']], 8)
      .seg('v', 'Vocabulary', [[32000, '32k'], [49152, '49k'], [128256, '128k']], 128256)
      .toggle('tied', 'Tied embeddings', true);
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), dh = s.h / 32;
      var emb = s.v * s.h * (s.tied ? 1 : 2);
      var attL = 2 * s.h * s.h + 2 * s.h * s.kv * dh, ffnL = 3 * s.h * s.h * s.m;
      var parts = [['Embeddings', emb, t.c[0]], ['Attention', attL * s.n, t.c[1]], ['Feed-forward', ffnL * s.n, t.c[2]]];
      var tot = emb + (attL + ffnL) * s.n, x = 16, bw = w - 32, y = 56, bh = 46, hit = null;
      S.text(ctx, 'Share of all parameters', x, 30, { size: 12 });
      L.spots = [];
      parts.forEach(function (p) {
        var pw = p[1] / tot * bw;
        L.spots.push([x + pw / 2, y + bh / 2]);
        ctx.fillStyle = p[2]; S.rr(ctx, x + 1, y, Math.max(1, pw - 2), bh, 4); ctx.fill();
        if (pw > 64) S.text(ctx, Math.round(p[1] / tot * 100) + '%', x + pw / 2, y + bh / 2, { align: 'center', col: '#ffffff', bold: true, size: 13 });
        if (L.mouse && L.mouse.x >= x && L.mouse.x < x + pw && L.mouse.y >= y && L.mouse.y <= y + bh) hit = p;
        p[3] = x; x += pw;
      });
      var lx = 16;
      parts.forEach(function (p) {
        ctx.fillStyle = p[2]; S.rr(ctx, lx, y + bh + 18, 11, 11, 3); ctx.fill();
        var lab = p[0] + '  ' + S.fmt(p[1]);
        S.text(ctx, lab, lx + 17, y + bh + 24, { col: t.ink, size: 12.5 });
        ctx.font = S.font(12.5); lx += ctx.measureText(lab).width + 40;
      });
      S.text(ctx, 'One layer: attention ' + S.fmt(attL) + ' + feed-forward ' + S.fmt(ffnL) + '.  Head size ' + S.num(dh, 1) + ', so key and value projections are ' + s.h + ' × ' + S.num(s.kv * dh, 0) + '.', 16, y + bh + 62, { size: 12 });
      S.text(ctx, s.tied ? 'Tied: one table serves as both input lookup and output layer.' : 'Untied: separate input and output tables, each ' + S.fmt(s.v * s.h) + '.', 16, y + bh + 84, { size: 12 });
      if (hit) S.tip(ctx, w, h, L.mouse.x, L.mouse.y, [hit[0], S.comma(hit[1]) + ' parameters', S.num(hit[1] / tot * 100, 1) + '% of the model']);
      L.kv([[S.fmt(tot), 'total parameters'], [S.num(emb / tot * 100, 1) + '%', 'in embeddings'], [S.num(ffnL / attL, 1) + '×', 'FFN vs attention per layer']],
        Math.abs(tot - 1.2357e9) < 2e6 ? 'This is the 1B ablation baseline. Try 32 key/value heads (plain multi-head attention): the model grows to 1.34B, which is why the playbook drops layers when comparing.' : null);
    };
  })();

  /* ---- evaluation formats ---- */
  (function () {
    var L = S.lab('formats', { title: 'Three ways to ask the same question', canvas: false, sim: true, caption: 'The log-probabilities are invented to show the scoring rule. A log-probability is the logarithm of the probability the model assigns to a piece of text; closer to zero means more likely.' });
    if (!L) return;
    L.seg('f', 'Formulation', [['mcf', 'Multiple choice (MCF)'], ['cf', 'Cloze (CF)'], ['fg', 'Free-form (FG)']], 'cf').toggle('norm', 'Normalize by character count', false);
    var C = [['Oxygen', -5.2], ['Carbon dioxide', -7.0], ['Nitrogen', -6.9], ['Helium', -6.6]];
    var box = S.el('div'); L.stage.appendChild(box);
    function table(rows, win, head) {
      return '<table><tr><th>' + head[0] + '</th><th class="n">' + head[1] + '</th><th></th></tr>' + rows.map(function (r, i) {
        return '<tr><td>' + r[0] + '</td><td class="n">' + r[1] + '</td><td>' + (i === win ? (i === 1 ? '<span class="ok">chosen · correct</span>' : '<span class="no">chosen · wrong</span>') : '') + '</td></tr>';
      }).join('') + '</table>';
    }
    L.update = function (s) {
      var html, sig = s.f + s.norm;
      if (box.getAttribute('data-sig') === sig) return;
      box.setAttribute('data-sig', sig);
      if (s.f === 'mcf') {
        html = '<pre class="tpl">Question: Which gas do plants absorb from the air?\nA. Oxygen\nB. Carbon dioxide\nC. Nitrogen\nD. Helium\nAnswer:<span class="mk"> ?</span></pre>' +
          '<p>The choices are in the prompt. The model is scored on which <b>letter</b> it finds most likely next.</p>' +
          table([[' A', '0.27'], [' B', '0.26'], [' C', '0.24'], [' D', '0.23']], 0, ['Next token', 'Probability']) +
          '<p>Early in training the model has not learned what the letters refer to, so the four probabilities are close to 25% each and the result is near chance. This is why the playbook keeps MCF for the main run.</p>';
      } else if (s.f === 'cf') {
        var sc = C.map(function (c) { return s.norm ? c[1] / c[0].length : c[1]; }), win = sc.indexOf(Math.max.apply(null, sc));
        html = '<pre class="tpl">Question: Which gas do plants absorb from the air?\nAnswer:<span class="mk"> …each candidate in turn…</span></pre>' +
          '<p>The choices are <b>not</b> shown. Each candidate answer is appended and the model reports how likely that text is.</p>' +
          table(C.map(function (c, i) { return [c[0] + ' <small>(' + c[0].length + ' characters)</small>', S.num(sc[i], 2)]; }), win, ['Candidate', s.norm ? 'Log-probability per character' : 'Total log-probability']) +
          (s.norm ? '<p>Dividing by length removes the penalty for long answers. The playbook scores cloze tasks this way.</p>' : '<p>Every extra token lowers the total, so short answers win unfairly. Switch on the normalization.</p>');
      } else {
        html = '<pre class="tpl">Question: Which gas do plants absorb from the air?\nAnswer:<span class="mk"> Plants take in carbon dioxide through their leaves.</span></pre>' +
          '<p>The model writes its own answer, one most-likely token at a time (greedy generation), and the text is checked against the reference.</p>' +
          '<p>This needs far more knowledge than picking from a list. The playbook finds it too hard for short pretraining ablations, and uses it for GSM8K, HumanEval and all evaluation of post-trained models.</p>';
      }
      box.innerHTML = html;
    };
  })();

  /* ---- signal vs noise ---- */
  (function () {
    var L = S.lab('noise', { title: 'Is the difference real?', sim: true, height: 320, caption: 'Each line is one training run. Setup B is truly better than A by the amount you set; seed noise is added on top. The percentage is the chance that comparing the average final scores names B as the winner.' });
    if (!L) return;
    var seed = 7;
    L.slider('d', 'True improvement of B', 0, 3, 0.1, 0.8, function (v) { return S.num(v, 1) + ' pts'; })
      .slider('sg', 'Seed noise (std. dev.)', 0.2, 2.5, 0.1, 1, function (v) { return S.num(v, 1) + ' pts'; })
      .slider('k', 'Seeds per setup', 1, 8, 1, 1, function (v) { return v; })
      .button('New seeds', function () { seed += 13; });
    function phi(z) { // normal CDF
      var t = 1 / (1 + 0.2316419 * Math.abs(z)), p = 1 - Math.exp(-z * z / 2) / 2.5066283 * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
      return z >= 0 ? p : 1 - p;
    }
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), b = { x: 46, y: 28, w: w - 150, h: h - 78 }, r = S.rng(seed), i, j;
      var A = S.axes(ctx, b, { x0: 0, x1: 45, y0: 24, y1: 46, xl: 'training tokens (billions)', yl: 'benchmark accuracy (%)', yf: function (v) { return v; }, xf: function (v) { return v; } });
      var mean = [0, 0];
      [0, 1].forEach(function (g) {
        for (i = 0; i < s.k; i++) {
          var off = S.gauss(r) * s.sg, pts = [], v = 0;
          for (j = 0; j <= 45; j++) {
            v = 25 + (15 + (g ? s.d : 0) + off) * (1 - Math.exp(-j / 14)) + S.gauss(r) * s.sg * 0.25;
            pts.push([A.X(j), A.Y(S.clamp(v, 24, 46))]);
          }
          S.path(ctx, pts, S.rgba(t.c[g], s.k > 1 ? 0.55 : 1), 1.8);
          mean[g] += v / s.k;
        }
      });
      [0, 1].forEach(function (g) {
        var y = A.Y(S.clamp(mean[g], 24, 46));
        S.dot(ctx, b.x + b.w + 6, y, 5, t.c[g], t.panel);
      });
      var gap = Math.abs(A.Y(mean[0]) - A.Y(mean[1])) < 16 ? 9 : 0, up = mean[1] >= mean[0] ? 1 : 0;
      S.text(ctx, 'A  ' + S.num(mean[0], 1), b.x + b.w + 16, A.Y(S.clamp(mean[0], 24, 46)) + (up ? gap : -gap), { col: t.ink, size: 12 });
      S.text(ctx, 'B  ' + S.num(mean[1], 1), b.x + b.w + 16, A.Y(S.clamp(mean[1], 24, 46)) + (up ? -gap : gap), { col: t.ink, size: 12 });
      var p = phi(s.d * Math.sqrt(s.k) / (s.sg * 1.4142)), right = mean[1] > mean[0];
      L.kv([[S.num(mean[1] - mean[0], 2) + ' pts', 'observed B − A'], [Math.round(p * 100) + '%', 'chance of the right call']],
        (s.d === 0 ? 'There is no true difference, so any "winner" is noise. ' : (right ? '<span class="ok">This draw picked B, the truly better setup.</span> ' : '<span class="no">This draw picked A, the worse setup.</span> ')) +
        (p < 0.8 ? 'A coin flip would be right 50% of the time. Lower the noise, add seeds, or look for a larger effect.' : 'The effect is large enough relative to the noise to trust.'));
    };
  })();

  /* ---- compute budget ---- */
  (function () {
    var L = S.lab('budget', { title: 'SmolLM3 pretraining compute, in GPU hours', tag: 'Playbook data', height: 210, caption: 'Total: 437,760 GPU hours. Evaluation added a little under 10,000 more and is not shown.' });
    if (!L) return;
    L.draw = function (ctx, w, h) {
      var t = S.t();
      S.hbars(ctx, w, h, L, [
        { label: 'Main pretraining run', v: 276480, col: t.c[0], val: '276,480', note: ['384 GPUs for 30 days', '63% of the total'] },
        { label: 'Ablations before the run', v: 69120, col: t.c[1], val: '69,120', note: ['192 GPUs for 15 days'] },
        { label: 'Ablations during the run', v: 46080, col: t.c[1], val: '46,080', note: ['192 GPUs for 10 days'] },
        { label: 'Restart and debugging', v: 46080, col: t.c[1], val: '46,080', note: ['384 GPUs for 3 days, then 192 for 4', 'See chapter 8'] }
      ], { left: w < 520 ? 150 : 190, right: 76, bottom: 8 });
    };
    L.out('<div class="legend"><span><i style="background:var(--s1)"></i>The run itself</span><span><i style="background:var(--s2)"></i>Ablations and debugging: 161,280 hours, 58% of the main run</span></div>');
  })();
})();
