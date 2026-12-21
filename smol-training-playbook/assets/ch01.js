/* Chapter 1: decision flow, goal mapper, iteration-speed simulation. */
(function () {
  'use strict';

  /* ---- decision flow ---- */
  (function () {
    var L = S.lab('decide', { title: 'Should you train your own model?', canvas: false, caption: 'The order of the questions follows the playbook: try existing models first, and train from scratch only for one of three reasons.' });
    if (!L) return;
    var Q = {
      a: { q: 'Can an existing open model do the job with better prompts or tools?', o: [['Yes', 'r1'], ['No', 'b']] },
      b: { q: 'Can fine-tuning an existing model on your data get there?', o: [['Yes', 'r2'], ['No', 'c']] },
      c: { q: 'Which of these describes your reason for training from scratch?', o: [['A research question only training can answer', 'r3'], ['A production constraint no existing model meets', 'r4'], ['A gap in open models we can fill', 'r5'], ['We have the GPUs', 'r6']] }
    };
    var R = {
      r1: ['Do not train. Prompt.', 'Prompt engineering costs days, not months. This is where most projects should stop.'],
      r2: ['Do not train from scratch. Fine-tune.', 'Fine-tuning reuses trillions of tokens of someone else\'s pretraining. Chapter 9 covers how.'],
      r3: ['Train, with a concrete hypothesis.', 'Write the question down and size the experiment to answer it. A vague question produces a vague result.'],
      r4: ['Train, sized to the constraint.', 'Domain vocabulary, deployment hardware or governance rules now set the model size, architecture and data.'],
      r5: ['Train, with a specific target.', 'Name the gap precisely, for example "the best 3B model for on-device use". This was SmolLM3\'s reason.'],
      r6: ['Stop. This is the failure the playbook warns about.', 'Compute is not a reason. Models built this way tend to go unused. Go back and find a "why".']
    };
    var path = [];
    function show() {
      var box = S.el('div', 'flow'), cur = 'a';
      path.forEach(function (p) {
        var d = S.el('div', 'q done', '<p>' + Q[p[0]].q + '</p><span class="pill">' + p[1] + '</span>');
        box.appendChild(d); cur = p[2];
      });
      if (Q[cur]) {
        var d = S.el('div', 'q', '<p>' + Q[cur].q + '</p>'), opts = S.el('div', 'opts');
        Q[cur].o.forEach(function (o) {
          var b = S.el('button', 'btn', o[0]); b.type = 'button';
          b.addEventListener('click', function () { path.push([cur, o[0], o[1]]); show(); });
          opts.appendChild(b);
        });
        d.appendChild(opts); box.appendChild(d);
      } else {
        box.appendChild(S.el('div', 'result', '<h5>' + R[cur][0] + '</h5><p>' + R[cur][1] + '</p>'));
      }
      if (path.length) {
        var again = S.el('button', 'btn', 'Start again'); again.type = 'button';
        again.addEventListener('click', function () { path = []; show(); });
        var wrap = S.el('div'); wrap.appendChild(again); box.appendChild(wrap);
      }
      L.stage.innerHTML = ''; L.stage.appendChild(box);
    }
    show();
  })();

  /* ---- goals to decisions ---- */
  (function () {
    var L = S.lab('goals', { title: 'From goals to design decisions', canvas: false, caption: 'The first three mappings are the playbook\'s own examples. The rest summarize how SmolLM3\'s constraints shaped its design.' });
    if (!L) return;
    var G = [
      ['Runs on a phone or laptop', 'Small, efficient model. Memory is the limit, so a dense design at a few billion parameters.'],
      ['Many languages', 'A tokenizer with a large vocabulary (100k entries or more) and multilingual training data.'],
      ['Very long documents', 'An architecture built for long context: hybrid designs, or positional-encoding choices such as NoPE made from day one.'],
      ['Short timeline (about three months)', 'Low architectural risk. Stay with a proven dense transformer; skip designs your tools do not support yet.'],
      ['Strong math and code', 'Dedicated math and code datasets in the mixture, and a tokenizer that handles digits well.'],
      ['Step-by-step reasoning on demand', 'Post-training data with and without reasoning traces, and a chat template with a mode switch.']
    ];
    var on = { 0: true, 1: true };
    var chips = S.el('div', 'chips'), list = S.el('ul', 'steps');
    list.style.marginTop = '12px';
    function show() {
      list.innerHTML = '';
      var any = false;
      G.forEach(function (g, i) { if (on[i]) { any = true; list.appendChild(S.el('li', '', '<b>' + g[0] + '</b>' + g[1])); } });
      if (!any) list.appendChild(S.el('li', '', 'Select at least one goal. Without a goal there is nothing to decide, which is the playbook\'s point.'));
    }
    G.forEach(function (g, i) {
      var b = S.el('button', 'chip', g[0]); b.type = 'button'; b.setAttribute('aria-pressed', String(!!on[i]));
      b.addEventListener('click', function () { on[i] = !on[i]; b.setAttribute('aria-pressed', String(!!on[i])); show(); });
      chips.appendChild(b);
    });
    L.stage.appendChild(chips); L.stage.appendChild(list); show();
  })();

  /* ---- iteration speed ---- */
  (function () {
    var L = S.lab('speed', { title: 'Why release cadence compounds', sim: true, height: 300, caption: 'A toy model: each release improves on the last by a fixed percentage. The numbers are not from the playbook; the shape of the argument is.' });
    if (!L) return;
    L.slider('m', 'Months per release', 2, 12, 1, 3, function (v) { return v + ' mo'; })
      .slider('g', 'Gain per release', 5, 40, 5, 20, function (v) { return v + '%'; });
    L.draw = function (ctx, w, h, s) {
      var t = S.t(), b = { x: 46, y: 26, w: w - 140, h: h - 74 };
      var lvl = function (m, months) { return Math.pow(1 + s.g / 100, Math.floor(months / m)); };
      var top = Math.max(lvl(s.m, 36), lvl(12, 36)) * 1.08;
      var A = S.axes(ctx, b, { x0: 0, x1: 36, y0: 1, y1: top, xt: [0, 6, 12, 18, 24, 30, 36], xl: 'months', yl: 'capability (first release = 1)', yf: function (v) { return S.num(v, 1) + '×'; } });
      var step = function (m) { var p = [], i; for (i = 0; i <= 36; i++) { if (i > 0 && i % m === 0) p.push([A.X(i), A.Y(lvl(m, i - 1))]); p.push([A.X(i), A.Y(lvl(m, i))]); } return p; };
      S.path(ctx, step(12), t.c[1], 2);
      S.path(ctx, step(s.m), t.c[0], 2.5);
      S.text(ctx, 'yearly team', b.x + b.w + 8, A.Y(lvl(12, 36)) + (lvl(12, 36) === lvl(s.m, 36) ? 14 : 0), { col: t.ink, size: 12 });
      S.text(ctx, 'your team', b.x + b.w + 8, A.Y(lvl(s.m, 36)), { col: t.ink, size: 12, bold: true });
      L.kv([[Math.floor(36 / s.m), 'releases in 3 years'], [S.num(lvl(s.m, 36), 1) + '×', 'your capability'], [S.num(lvl(12, 36), 1) + '×', 'yearly team'], [S.num(lvl(s.m, 36) / lvl(12, 36), 1) + '×', 'your lead']]);
    };
  })();
})();
