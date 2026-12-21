/* Overview: chapter cards and the run timeline. */
(function () {
  'use strict';
  var blurbs = [
    null,
    ['Most failed projects trained a model nobody needed. Walk the decision, then see why iteration speed compounds.', ['decision flow', 'goal mapper']],
    ['Count parameters, compare evaluation formats and see how noise hides a real difference between two experiments.', ['parameter calculator', 'eval formats', 'noise simulator']],
    ['Rotate the key-value cache to see why long context eats memory, and how sharing heads shrinks it.', ['3D cache', 'attention masks']],
    ['Position as rotation: spin the dials, watch the helix, and stretch a 4k-token model to 128k.', ['3D helix', 'RoPE dials', 'mask explorer']],
    ['Route tokens through a mixture of experts, find where linear attention wins, and compare tokenizers.', ['router animation', 'tokenizer chart']],
    ['Roll an optimizer down a loss surface, reshape learning-rate schedules and plot who trains on how much.', ['3D loss surface', 'schedules', 'scaling map']],
    ['Raise one data source and watch the others shrink. Then follow the three-stage curriculum.', ['mixture sliders', 'curriculum']],
    ['Four mysteries from the real run, including the one-line bug that forced a restart after 1T tokens.', ['case files', 'seed bug demo']],
    ['Build the chat template, pack sequences, and compare fine-tuning, preference optimization and reinforcement learning.', ['template builder', 'packing', 'results']],
    ['From registers to network storage: bandwidth ladders, the roofline model and a 384-GPU cluster in 3D.', ['3D cluster', 'roofline', 'GPU calculator']]
  ];
  var cards = document.getElementById('cards');
  if (cards) S.chapters.forEach(function (c, i) {
    if (!i) return;
    var li = S.el('li');
    li.innerHTML = '<a class="card" href="' + c[0] + '"><i>CHAPTER ' + i + '</i><h3>' + c[1] + '</h3><p>' + blurbs[i][0] + '</p><em>' +
      blurbs[i][1].map(function (b) { return '<span class="pill">' + b + '</span>'; }).join('') + '</em></a>';
    cards.appendChild(li);
  });

  /* Timeline: token axis 0 to 11.1T for pretraining, then fixed-width post-training blocks. */
  var EV = [
    { at: 0, name: 'Before launch', ch: 2, text: 'More than 100 ablations on a 1B and a 3B model chose the architecture, optimizer settings and data mixture. Ablations and debugging used 161,280 GPU-hours, more than half the cost of the main run.' },
    { at: 0.02, name: 'Launch, and three throughput mysteries', ch: 8, text: 'Within hours, training speed collapsed. The causes were network storage evicting data, then a dataloader whose index grew with the step count, then unshuffled batches that made the loss noisy.' },
    { at: 1, name: 'Restart at 1T tokens', ch: 8, text: 'Evaluations showed the 3B model doing worse than the older 1.7B model at the same point. The cause was one line: every tensor-parallel shard used the same random seed. The team fixed it and started over.' },
    { at: 4.5, name: 'Stage 1: base mixture (8T tokens)', ch: 7, text: 'English web, multilingual web, code and math in a 75 / 12 / 10 / 3 split, at a 4,096-token context length.' },
    { at: 9, name: 'Stage 2: high-quality injection (2T)', ch: 7, text: 'Better math and code data (Stack-Edu, FineMath4+, InfiWebMath4+, MegaMath) is mixed in while the learning rate is still high.' },
    { at: 10.55, name: 'Stage 3: learning-rate decay (1.1T)', ch: 6, text: 'The learning rate decays over the final 10% of tokens while reasoning and question-answer data is upsampled. Data seen late has a strong effect on final behavior.' },
    { at: 11.35, name: 'Long-context extension', ch: 4, text: 'Two short phases of 50B tokens each stretch the context from 4k to 32k, then to 64k tokens. A technique called YaRN extends that to 128k at inference time.' },
    { at: 11.85, name: 'Supervised fine-tuning', ch: 9, text: 'The base model learns the chat format and two modes, /think and /no_think, from about 76M tokens of conversations.' },
    { at: 12.35, name: 'Preference optimization', ch: 9, text: 'Pairs of better and worse answers teach the model what "better" means. The APO-zero method improved instruction following by 15 to 20 points.' }
  ];
  var L = S.lab('timeline', { title: 'SmolLM3 from first token to release', height: 150, caption: 'Pretraining widths are to scale in tokens. The three post-training blocks at the right are not to scale; they used far fewer tokens.' });
  if (!L) return;
  L.s.i = 2;
  var chips = S.el('div', 'chips');
  EV.forEach(function (e, i) {
    var b = S.el('button', 'chip', e.name); b.type = 'button';
    b.addEventListener('click', function () { L.s.i = i; L.redraw(); });
    chips.appendChild(b); e.b = b;
  });
  L.ctl.appendChild(chips);
  var SEG = [[0, 8, 'Stage 1', 0], [8, 10, 'Stage 2', 1], [10, 11.1, 'Stage 3', 2], [11.1, 11.6, 'Long ctx', 6], [11.6, 12.1, 'SFT', 4], [12.1, 12.6, 'APO', 7]];
  L.draw = function (ctx, w, h, s) {
    var t = S.t(), x0 = 14, x1 = w - 14, X = function (v) { return x0 + (x1 - x0) * v / 12.6; }, y = 52, bh = 34;
    L.spots = EV.map(function (e) { return [X(e.at), y + bh / 2]; });
    SEG.forEach(function (g) {
      var a = X(g[0]) + 1, b = X(g[1]) - 1;
      S.rr(ctx, a, y, b - a, bh, 5); ctx.fillStyle = t.c[g[3]]; ctx.fill();
      if (b - a > 46) S.text(ctx, g[2], (a + b) / 2, y + bh / 2, { align: 'center', col: '#ffffff', size: 12, bold: true });
    });
    [0, 2, 4, 6, 8, 10].forEach(function (v) { S.text(ctx, v + 'T', X(v), y + bh + 14, { align: 'center', size: 11 }); });
    S.text(ctx, 'tokens seen in pretraining', X(5), y + bh + 32, { align: 'center', size: 11 });
    S.text(ctx, 'post-training', X(12.1), y + bh + 14, { align: 'center', size: 11 });
    if (L.mouse && L.mouse.y > y - 6 && L.mouse.y < y + bh + 6) {
      var best = 0, bd = 1e9;
      EV.forEach(function (v, i) { var d = Math.abs(X(v.at) - L.mouse.x); if (d < bd) { bd = d; best = i; } });
      if (best !== s.i) { s.i = best; L.redraw(); }
    }
    var e = EV[s.i], ex = X(e.at);
    ctx.strokeStyle = t.ink; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(ex, y - 14); ctx.lineTo(ex, y + bh + 4); ctx.stroke();
    S.dot(ctx, ex, y - 16, 6, t.ink, t.panel);
    S.text(ctx, e.name, S.clamp(ex, 110, w - 110), y - 36, { align: 'center', col: t.ink, size: 13, bold: true });
  };
  L.update = function (s) {
    var e = EV[s.i];
    EV.forEach(function (v, i) { v.b.setAttribute('aria-pressed', String(i === s.i)); });
    L.out('<div class="verdict">' + e.text + ' <a href="' + S.chapters[e.ch][0] + '">Chapter ' + e.ch + ': ' + S.chapters[e.ch][1] + ' →</a></div>');
  };
})();
