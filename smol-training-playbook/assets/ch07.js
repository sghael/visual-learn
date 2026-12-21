/* Chapter 7: mixture budget, repetition, curriculum stages, annealing ablations. */
(function () {
  'use strict';

  /* ---- mixture ---- */
  (function () {
    var L = S.lab('mix', { title: 'Build a stage 1 mixture', tag: 'Computed from playbook figures', height: 250, caption: 'English web takes whatever the other three leave. "Passes" is the share × 8T tokens (stage 1) ÷ the supply the playbook reports; one pass means every token is seen once. The warnings repeat the playbook\'s findings at specific values. Nothing here predicts benchmark scores.' });
    if (!L) return;
    L.slider('ml', 'Multilingual', 0, 40, 1, 12, function (v) { return v + '%'; })
      .slider('code', 'Code', 0, 40, 1, 10, function (v) { return v + '%'; })
      .slider('math', 'Math', 0, 20, 1, 3, function (v) { return v + '%'; })
      .button('SmolLM3 mixture', function (l) { l.set.ml(12); l.set.code(10); l.set.math(3); });
    var SUP = [5.1e12, 628e9, null, 54e9], NM = ['English web', 'Multilingual web', 'Code', 'Math'];
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), sh = [100 - s.ml - s.code - s.math, s.ml, s.code, s.math], x = 16, bw = w - 32, i, hov = -1;
      S.text(ctx, 'Share of stage 1 training tokens', 16, 20, { size: 12 });
      var segs = [];
      L.spots = [];
      sh.forEach(function (v, k) {
        var sw = bw * Math.max(0, v) / 100;
        if (sw > 0.5) {
          L.spots.push([x + sw / 2, 58]);
          S.rr(ctx, x + 1, 36, Math.max(1, sw - 2), 44, 4); ctx.fillStyle = t.c[k]; ctx.fill();
          if (sw > 34) S.text(ctx, v + '%', x + sw / 2, 58, { align: 'center', col: '#ffffff', bold: true, size: 13 });
          if (L.mouse && L.mouse.y > 30 && L.mouse.y < 86 && L.mouse.x >= x && L.mouse.x < x + sw) hov = k;
        }
        segs.push([x, sw]); x += sw;
      });
      var rowY = 112, cw = (w - 32) / (w < 520 ? 2 : 4);
      sh.forEach(function (v, k) {
        var cx = 16 + cw * (k % (w < 520 ? 2 : 4)), cy = rowY + (w < 520 ? Math.floor(k / 2) * 62 : 0);
        S.dot(ctx, cx + 6, cy, 5, t.c[k]);
        S.text(ctx, NM[k], cx + 18, cy, { size: 12.5, col: t.ink, bold: true });
        var tok = v / 100 * 8e12, p = SUP[k] ? tok / SUP[k] : null;
        S.text(ctx, S.fmt(tok, 1) + ' tokens', cx + 18, cy + 18, { size: 12 });
        S.text(ctx, p == null ? 'supply not stated' : S.num(p, 1) + (p === 1 ? ' pass' : ' passes') + ' over ' + S.fmt(SUP[k], 1), cx + 18, cy + 35, { size: 12, col: p != null && p > 5 ? t.bad : t.mut });
      });
      if (hov >= 0) S.tip(ctx, w, h, L.mouse.x, L.mouse.y, [NM[hov] + ': ' + sh[hov] + '%', S.fmt(sh[hov] / 100 * 8e12, 1) + ' of 8T stage 1 tokens']);
      var msgs = [];
      if (sh[0] < 40) msgs.push('<span class="no">English web is under 40%.</span> The playbook expected English to remain the main language of use.');
      if (s.code >= 25) msgs.push('<span class="no">Code at 25% or more.</span> At 25% the playbook saw significant drops on HellaSwag, ARC-C and MMLU.');
      if (s.math / 100 * 8e12 / 54e9 > 5) msgs.push('<span class="no">Math would be repeated more than five times.</span> This is the limit that kept SmolLM3 at 3%.');
      if (s.ml / 100 * 8e12 / 628e9 > 3) msgs.push('<span class="meh">Multilingual data would be repeated more than three times.</span> The playbook notes that going much above 12% would have required more repetition.');
      if (s.code === 0) msgs.push('<span class="meh">No code.</span> English benchmarks were no worse at 0% than at 10%, but the model would not learn to program.');
      if (!msgs.length) msgs.push(s.ml === 12 && s.code === 10 && s.math === 3 ? '<span class="ok">This is SmolLM3\'s stage 1 mixture:</span> 75 / 12 / 10 / 3.' : 'No playbook warning applies to this mixture. That does not make it good: only an ablation can tell.');
      L.out('<div class="verdict">' + msgs.join('<br>') + '</div>');
    };
  })();

  /* ---- repetition ---- */
  (function () {
    var L = S.lab('repeat', { title: 'Stricter filtering means more repetition', tag: 'Computed from playbook figures', height: 300, caption: 'A thought experiment using two playbook numbers: 5.1T tokens of English web data, and an 11T-token run that is 75% English web. The filter is hypothetical; the playbook did not run it.' });
    if (!L) return;
    L.slider('k', 'Keep the best', 5, 100, 5, 100, function (v) { return v + '% of the English web data'; });
    var need = 0.75 * 11e12, sup = 5.1e12;
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), b = { x: 46, y: 30, w: w - 66, h: h - 84 }, i, pts = [];
      var A = S.axes(ctx, b, { x0: 5, x1: 100, y0: 0, y1: 35, xt: [5, 25, 50, 75, 100], xf: function (v) { return v + '%'; }, yt: [0, 5, 10, 20, 30], yl: 'times each kept token is seen', xl: 'share of the data kept after filtering' });
      for (i = 5; i <= 100; i++) pts.push([A.X(i), A.Y(need / (sup * i / 100))]);
      ctx.fillStyle = S.rgba(t.bad, 0.07); ctx.fillRect(b.x, b.y, b.w, A.Y(5) - b.y);
      S.text(ctx, w < 520 ? 'more than 5 passes' : 'more than 5 passes: the level the playbook avoided for math', b.x + b.w - 6, b.y + 10, { size: 11, align: 'right' });
      S.path(ctx, pts, t.c[0], 2.5);
      var v = need / (sup * s.k / 100);
      S.path(ctx, [[A.X(s.k), b.y + b.h], [A.X(s.k), A.Y(v)]], t.mut, 1, [3, 4]);
      S.dot(ctx, A.X(s.k), A.Y(v), 6, t.c[0], t.panel);
      if (L.mouse && L.mouse.x >= b.x && L.mouse.x <= b.x + b.w) {
        var k = S.clamp(Math.round(5 + (L.mouse.x - b.x) / b.w * 95), 5, 100), vv = need / (sup * k / 100);
        S.dot(ctx, A.X(k), A.Y(vv), 4, t.c[0], t.panel);
        S.tip(ctx, w, h, L.mouse.x, L.mouse.y, ['Keep ' + k + '%', S.fmt(sup * k / 100, 1) + ' tokens remain', S.num(vv, 1) + ' passes']);
      }
      L.kv([[S.fmt(sup * s.k / 100, 1), 'tokens left after filtering'], [S.fmt(need, 1), 'English web tokens the run needs'], [S.num(v, 1) + '×', 'passes over the kept data']],
        v > 5 ? '<span class="no">Heavy repetition.</span> The model would see every kept document ' + S.num(v, 0) + ' times.' : (v > 2 ? '<span class="meh">Noticeable repetition.</span>' : '<span class="ok">Little repetition.</span> Even with no filtering, the run needs each token about 1.6 times.'));
    };
  })();

  /* ---- curriculum ---- */
  (function () {
    var L = S.lab('curric', { title: 'SmolLM3\'s three pretraining stages', tag: 'Playbook data', height: 210, caption: 'Bar widths are proportional to tokens. The playbook gives each stage\'s length and what was introduced; the exact per-stage percentages live in the SmolLM GitHub configs and are not reproduced here. Hover a stage, or click it to keep it selected. On a keyboard, use the arrow keys and Enter.' });
    if (!L) return;
    var ST = [
      ['Stage 1', 'Base training', 8, 'Plentiful sources at fixed shares of 75 / 12 / 10 / 3: FineWeb-Edu and DCLM for English web, FineWeb2 and FineWeb2-HQ for other languages, The Stack v2 and StarCoder2 for code, FineMath3+ and InfiWebMath3+ for math.'],
      ['Stage 2', 'High-quality injection', 2, 'Filtered, higher-quality sets are introduced: Stack-Edu for code, FineMath4+ and InfiWebMath4+ for math, MegaMath for advanced math, plus Q&amp;A data, synthetic rewrites and interleaved text-and-code.'],
      ['Stage 3', 'Decay, with reasoning data', 1.1, 'During the learning-rate decay, high-quality code and math are upsampled further and instruction and reasoning sets arrive: OpenMathReasoning, OpenCodeReasoning and OpenMathInstruct.']
    ];
    L.s.sel = 0;
    L.cv.addEventListener('click', function () { if (L.hv != null && L.hv >= 0) { L.s.sel = L.hv; L.redraw(); } });
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), x = 16, bw = w - 32, tot = 11.1, y = 44, bh = 64, hv = -1;
      L.spots = [];
      ST.forEach(function (st, i) {
        var sw = bw * st[2] / tot;
        L.spots.push([x + sw / 2, y + bh / 2]);
        if (L.mouse && L.mouse.x >= x && L.mouse.x < x + sw && L.mouse.y > y - 10 && L.mouse.y < y + bh + 40) hv = i;
        var on = i === (hv >= 0 ? hv : s.sel);
        S.rr(ctx, x + 1.5, y, sw - 3, bh, 6); ctx.fillStyle = on ? t.c[0] : S.mix(t.soft, t.c[0], 0.3); ctx.fill();
        var small = sw < 96;
        S.text(ctx, small ? (i + 1) + '' : st[0], x + sw / 2, y + bh / 2 - (small ? 0 : 9), { align: 'center', col: on ? '#ffffff' : t.ink, bold: true, size: 13 });
        if (!small) S.text(ctx, S.num(st[2], 1) + 'T tokens', x + sw / 2, y + bh / 2 + 10, { align: 'center', col: on ? '#ffffff' : t.ink, size: 12 });
        x += sw;
      });
      L.hv = hv;
      var X = function (v) { return 16 + bw * v / tot; };
      [0, 2, 4, 6, 8, 10, 11.1].forEach(function (v) { S.path(ctx, [[X(v), y + bh + 6], [X(v), y + bh + 11]], t.mut, 1); if (v === 10 && w < 560) return; S.text(ctx, v === 11.1 ? '11.1T' : v + (v ? 'T' : ''), X(v), y + bh + 22, { size: 11, align: v === 11.1 ? 'right' : (v === 10 && w < 560 ? 'right' : 'center') }); });
      S.text(ctx, 'tokens seen', 16, y + bh + 44, { size: 11.5 });
      S.text(ctx, 'plentiful data first', 16, 22, { size: 12 }); S.text(ctx, 'scarce, high-quality data last', w - 16, 22, { size: 12, align: 'right' });
      var st = ST[hv >= 0 ? hv : s.sel];
      L.out('<div class="result"><h5>' + st[0] + ': ' + st[1] + ' (' + S.num(st[2], 1) + 'T tokens, 4k context)</h5><p>' + st[3] + '</p></div>');
    };
  })();

  /* ---- annealing ablation ---- */
  (function () {
    var L = S.lab('anneal', { title: 'An annealing ablation', tag: 'Playbook method', height: 280, caption: 'A diagram of the experiment design, not a result. The branch lengths are exaggerated: 50B tokens is under 1% of the 7T tokens that came before it.' });
    if (!L) return;
    L.seg('c', 'Candidate dataset', [['MegaMath', 'MegaMath'], ['Stack-Edu', 'Stack-Edu'], ['FineMath4+', 'FineMath4+']], 'MegaMath');
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), x0 = 24, x1 = w - 24, y = h * 0.46, bx = x0 + (x1 - x0) * 0.6, ex = Math.min(x1, bx + (x1 - x0) * 0.34);
      S.path(ctx, [[x0, y], [bx, y]], t.c[0], 4);
      S.path(ctx, [[bx, y], [x1, y]], S.rgba(t.c[0], 0.3), 4, [2, 7]);
      S.text(ctx, w < 520 ? 'main run' : 'main run, stage 1 mixture', x0, y - 16, { size: 12, col: t.ink });
      S.text(ctx, '0', x0, y + 18, { size: 11 });
      S.dot(ctx, bx, y, 7, t.ink, t.panel);
      S.text(ctx, w < 520 ? 'checkpoint, ~7T' : 'checkpoint at about 7T tokens', w < 520 ? bx - 10 : bx, y - 18, { size: 12, col: t.ink, bold: true, align: w < 520 ? 'right' : 'center' });
      var up = y - 74, dn = y + 78;
      ctx.beginPath(); ctx.moveTo(bx, y); ctx.bezierCurveTo(bx + 40, y, bx + 30, dn, bx + 80, dn); ctx.lineTo(ex, dn); ctx.strokeStyle = t.c[1]; ctx.lineWidth = 3.5; ctx.stroke();
      S.dot(ctx, ex, dn, 5, t.c[1], t.panel);
      S.text(ctx, (w < 520 ? '+50B: 40% old mix + 60% ' : '+50B tokens: 40% stage 1 mix + 60% ') + s.c, ex, dn + 20, { size: 12, col: t.ink, align: 'right' });
      ctx.beginPath(); ctx.moveTo(bx, y); ctx.bezierCurveTo(bx + 40, y, bx + 30, up, bx + 80, up); ctx.lineTo(ex, up); ctx.strokeStyle = t.c[2]; ctx.lineWidth = 3.5; ctx.stroke();
      S.dot(ctx, ex, up, 5, t.c[2], t.panel);
      S.text(ctx, '+50B tokens of another candidate', ex, up - 16, { size: 12, col: t.ink, align: 'right' });
      S.path(ctx, [[ex + 10, up], [ex + 10, dn]], t.mut, 1, [3, 3]);
      ctx.save(); ctx.translate(ex + 22, (up + dn) / 2); ctx.rotate(Math.PI / 2); S.text(ctx, 'compare evaluations', 0, 0, { size: 11.5, align: 'center' }); ctx.restore();
    };
    L.update = function (s) {
      L.kv([['7T', 'tokens already trained, reused for free'], ['50B', 'tokens per experiment'], ['40 / 60', 'old mixture / ' + s.c]],
        'The 40% keeps the 75 / 12 / 10 / 3 split, so the model does not forget its base while it is exposed to ' + s.c + '. Each candidate costs 50B tokens instead of a new run from scratch, and it is tested where it will be used: late in training.');
    };
  })();
})();
