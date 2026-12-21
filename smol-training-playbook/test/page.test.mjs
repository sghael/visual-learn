// Headless browser regression tests. Uses installed Chrome locally and bundled
// Chromium in CI. TEST_BASE_URL checks a served copy, such as the published one.
// CAPTURE=<dir> also writes viewport-sized screenshots of every page.
import { test, describe, before, after } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { chromium } from 'playwright';

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const BASE = process.env.TEST_BASE_URL || pathToFileURL(root).href + '/';
const FIGURES = {
  'index': 1, '01-compass': 3, '02-ablations': 4, '03-attention': 5, '04-position': 6, '05-moe': 5,
  '06-optimization': 5, '07-data': 4, '08-marathon': 4, '09-post-training': 6, '10-infrastructure': 5,
};
const ANIMATED = [['03-attention', 'kv3d'], ['04-position', 'helix'], ['05-moe', 'router'], ['06-optimization', 'surface'], ['10-infrastructure', 'cluster']];
let browser;

before(async () => {
  try { browser = await chromium.launch({ channel: 'chrome', headless: true }); }
  catch { browser = await chromium.launch({ headless: true }); }
});
after(async () => { if (browser) await browser.close(); });

async function open(name, { width = 1440, reduced = false } = {}) {
  const context = await browser.newContext({ viewport: { width, height: 900 }, reducedMotion: reduced ? 'reduce' : 'no-preference' });
  if (!process.env.CAPTURE) await context.route(/fonts\.(googleapis|gstatic)\.com/, r => r.fulfill({ status: 200, contentType: 'text/css', body: '' }));
  const page = await context.newPage(), errors = [];
  page.on('pageerror', e => errors.push('pageerror: ' + e.message));
  page.on('console', m => { if (m.type() === 'error') errors.push('console: ' + m.text()); });
  await page.addInitScript(() => { // record the smallest text drawn on any canvas
    window.smallestText = 99;
    const fill = CanvasRenderingContext2D.prototype.fillText;
    CanvasRenderingContext2D.prototype.fillText = function (...a) {
      window.smallestText = Math.min(window.smallestText, parseFloat(this.font.match(/([\d.]+)px/)[1]));
      return fill.apply(this, a);
    };
  });
  await page.goto(BASE + name + '.html');
  await page.evaluate(() => document.fonts.ready);
  await settle(page);
  return { page, errors, close: () => context.close() };
}
const settle = page => page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(r)))));
const picture = (page, id) => page.locator(`#${id} canvas`).evaluate(c => c.toDataURL());
const output = async (page, id) => (await page.locator(`#${id} .lab-out`).innerText()).replace(/\s+/g, ' ');
const button = (page, id, name) => page.locator(`#${id}`).getByRole('button', { name, exact: true });
async function slide(page, id, label, value) {
  await page.locator(`#${id} label.ctl`, { hasText: label }).locator('input').evaluate((e, v) => { e.value = v; e.dispatchEvent(new Event('input')); }, value);
  await settle(page);
}

describe('every page', { concurrency: 4 }, () => {
  for (const width of [1440, 390]) for (const [name, count] of Object.entries(FIGURES)) {
    test(`${name} renders cleanly at ${width}px`, async () => {
      const { page, errors, close } = await open(name, { width });
      try {
        assert.equal(await page.locator('.lab').count(), count);
        const r = await page.evaluate(() => {
          const W = document.documentElement.clientWidth, off = [];
          let small = 99;
          document.querySelectorAll('body *').forEach(e => {
            const b = e.getBoundingClientRect(), inner = e.parentElement.closest('.scroll, .eq, pre, .menu ol');
            if (!inner && b.width && (b.left < -1 || b.right > W + 1)) off.push(`${e.tagName}.${e.className} ${Math.round(b.left)}..${Math.round(b.right)}`);
            if (e.closest('.lab') && b.width && e.innerText && !e.closest('sup, sub')) small = Math.min(small, parseFloat(getComputedStyle(e).fontSize));
          });
          return { extra: document.documentElement.scrollWidth - W, off, small, canvas: window.smallestText };
        });
        assert.equal(r.extra, 0, 'page scrolls sideways');
        assert.deepEqual(r.off, [], 'elements outside the page');
        assert.ok(r.small >= 11 && r.canvas >= 11, `text below 11px: ${r.small}, ${r.canvas}`);
        assert.deepEqual(errors, []);
        if (process.env.CAPTURE) {
          const h = await page.evaluate(() => document.documentElement.scrollHeight);
          await page.setViewportSize({ width, height: 2400 });
          for (let y = 0, i = 0; y < h; y += 2340, i++) {
            await page.evaluate(v => window.scrollTo(0, v), y); await settle(page); await settle(page);
            fs.mkdirSync(process.env.CAPTURE, { recursive: true });
            await page.screenshot({ path: path.join(process.env.CAPTURE, `${name}-${width}-${i}.png`) });
          }
        }
      } finally { await close(); }
    });
  }

  for (const name of Object.keys(FIGURES)) test(`${name}: every control works without an error`, async () => {
    const { page, errors, close } = await open(name, { width: 1100 });
    try {
      await page.evaluate(() => {
        document.querySelectorAll('.lab').forEach(lab => {
          lab.querySelectorAll('input[type=range]').forEach(i => [i.min, i.max].forEach(v => { i.value = v; i.dispatchEvent(new Event('input')); }));
          const n = lab.querySelectorAll('button, input[type=checkbox]').length;
          for (let k = 0; k < n; k++) { const e = lab.querySelectorAll('button, input[type=checkbox]')[k]; if (e) e.click(); }
        });
      });
      await settle(page);
      assert.deepEqual(errors, []);
      assert.equal(await page.locator('.lab-out', { hasText: /NaN|undefined/ }).count(), 0);
    } finally { await close(); }
  });

  test('internal links point to pages that exist', async () => {
    for (const name of Object.keys(FIGURES)) {
      const { page, close } = await open(name);
      try {
        const links = await page.locator('a[href]').evaluateAll(a => a.map(e => e.getAttribute('href')));
        for (const l of links.filter(l => !/^(https?:|\.\.\/$|#)/.test(l))) assert.ok(fs.existsSync(path.join(root, l)), `${name} links to ${l}`);
      } finally { await close(); }
    }
  });
});

describe('animation', { concurrency: 4 }, () => {
  for (const [name, id] of ANIMATED) {
    test(`${id} rests until Play, then pauses and resets`, async () => {
      const { page, errors, close } = await open(name);
      try {
        await page.locator(`#${id}`).scrollIntoViewIfNeeded(); await page.mouse.move(0, 0); await settle(page);
        const label = await page.locator(`#${id} .play`).innerText(), rest = await picture(page, id);
        await page.waitForTimeout(250);
        assert.equal(await picture(page, id), rest, 'moved before Play');
        await page.locator(`#${id} .play`).click(); await page.waitForTimeout(400);
        assert.notEqual(await picture(page, id), rest, 'Play did nothing');
        await button(page, id, 'Pause').click(); await settle(page);
        const paused = await picture(page, id); await page.waitForTimeout(200);
        assert.equal(await picture(page, id), paused, 'moved while paused');
        await button(page, id, 'Reset').click(); await settle(page);
        assert.equal(await page.locator(`#${id} .play`).innerText(), label);
        assert.equal(await picture(page, id), rest, 'Reset did not restore the resting state');
        assert.deepEqual(errors, []);
      } finally { await close(); }
    });
    test(`${id} advances only by steps with reduced motion`, async () => {
      const { page, close } = await open(name, { reduced: true });
      try {
        const rest = await picture(page, id);
        await button(page, id, 'Step').click(); await page.mouse.move(0, 0); await settle(page);
        const one = await picture(page, id);
        assert.notEqual(one, rest); await page.waitForTimeout(200);
        assert.equal(await picture(page, id), one);
      } finally { await close(); }
    });
  }

  test('router: switching layout during playback shows the new model', async () => {
    const { page, errors, close } = await open('05-moe');
    try {
      await button(page, 'router', 'Play').click();
      for (const [b, n] of [['Kimi K2', '385'], ['Mixtral', '8'], ['DeepSeek-V3', '257']]) {
        await button(page, 'router', b).click(); await page.waitForTimeout(120);
        assert.match(await output(page, 'router'), new RegExp('^' + n + '\\b'));
      }
      assert.deepEqual(errors, []);
    } finally { await close(); }
  });

  test('router: balancing off collapses traffic, on spreads it', async () => {
    const { page, close } = await open('05-moe');
    try {
      const idle = async () => +(await output(page, 'router')).match(/(\d+)% experts nearly idle/)[1];
      const on = await idle();
      await page.locator('#router input[type=checkbox]').uncheck(); await settle(page);
      const off = await idle();
      assert.ok(on < 20 && off > 60, `idle share ${on}% balanced, ${off}% unbalanced`);
    } finally { await close(); }
  });
});

describe('keyboard and computed values', { concurrency: 4 }, () => {
  test('arrow keys rotate a 3D figure and inspect a chart', async () => {
    const { page, close } = await open('10-infrastructure');
    try {
      for (const id of ['cluster', 'ladder']) {
        const rest = await picture(page, id);
        await page.locator(`#${id} canvas`).focus(); await page.keyboard.press('ArrowRight'); await settle(page);
        assert.notEqual(await picture(page, id), rest, id);
        if (id === 'ladder') { await page.keyboard.press('Escape'); await settle(page); assert.equal(await picture(page, id), rest); }
      }
    } finally { await close(); }
  });

  for (const width of [1440, 390]) test(`arrow keys reach every item of every discrete figure at ${width}px`, async () => {
    const all = [];
    for (const name of Object.keys(FIGURES)) {
      const { page, close } = await open(name, { width });
      try {
        all.push(...await page.evaluate(() => {
          const draw = S.tip, bad = []; let tip = '';
          S.tip = (...a) => { tip = a[5].join('|'); draw(...a); };
          const walk = L => {
            const c = L.root.querySelector('canvas'), seen = new Set(), key = k => { c.dispatchEvent(new KeyboardEvent('keydown', { key: k })); tip = ''; L.render(); seen.add(tip || c.toDataURL()); };
            const n = L.spots.length;
            key('Escape'); seen.clear();
            for (let i = 0; i < n; i++) key('ArrowRight');
            if (seen.size !== n) bad.push(`${L.root.id}: ${seen.size} of ${n}`);
            key('Escape');
          };
          for (const L of S.labs.filter(L => L.spots)) {
            walk(L);
            if (['pack', 'stages'].includes(L.root.id)) { L.set[L.root.id === 'pack' ? 'pack' : 'm'](L.root.id === 'pack' ? true : 'qwen'); L.render(); walk(L); }
          }
          return bad;
        }));
      } finally { await close(); }
    }
    assert.deepEqual(all, []);
  });

  test('arrow keys scroll wide figures to the selection at 390px', async () => {
    let wide = 0;
    for (const name of Object.keys(FIGURES)) {
      const { page, close } = await open(name, { width: 390 });
      try {
        const r = await page.evaluate(() => {
          const labs = S.labs.filter(L => L.cv && L.inspects && !L.turn && L.stage.scrollWidth > L.stage.clientWidth + 1), bad = [];
          for (const L of labs) for (const key of ['ArrowRight', 'ArrowLeft']) for (let i = 0; i < (L.spots ? L.spots.length : 100); i++) {
            L.cv.dispatchEvent(new KeyboardEvent('keydown', { key })); L.render();
            const c = L.cv.getBoundingClientRect(), v = L.stage.getBoundingClientRect(), x = c.left + L.mouse.x;
            if (x < v.left || x > v.right) bad.push(`${L.root.id} ${key} ${i}`);
          }
          return { n: labs.length, bad };
        });
        assert.deepEqual(r.bad, [], name); wide += r.n;
        for (const stage of await page.locator('.lab-stage.scroll').all()) {
          const ring = () => stage.evaluate(e => { const c = getComputedStyle(e), b = e.getBoundingClientRect(); return [c.outlineStyle, c.outlineWidth, b.left >= 6 && b.right <= innerWidth - 6]; });
          assert.equal((await ring())[0], 'none');
          await stage.locator('canvas').focus(); await page.keyboard.press('ArrowRight');
          assert.deepEqual(await ring(), ['solid', '3px', true], name);
          await page.keyboard.press('Escape'); await stage.locator('canvas').blur();
        }
        if (name === '03-attention') {
          /* the last word and the weight on the word before it are both on screen */
          const seen = await page.evaluate(() => {
            const L = S.labs.find(l => l.cv && l.spots && l.stage.scrollWidth > l.stage.clientWidth + 1), n = L.spots.length;
            for (let i = 0; i < n; i++) { L.cv.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight' })); L.render(); }
            const c = L.cv.getBoundingClientRect(), v = L.stage.getBoundingClientRect();
            return [n - 2, n - 1].map(i => { const x = c.left + L.spots[i][0]; return x > v.left && x < v.right; });
          });
          assert.deepEqual(seen, [true, true]);
          assert.match(await output(page, 'attn'), /Query: tired.*Weights: The \d+%, .*was \d+%/);
        }
      } finally { await close(); }
    }
    assert.ok(wide > 0, 'no wide figure was checked');
  });

  test('a keyboard user can select a curriculum stage', async () => {
    const { page, close } = await open('07-data');
    try {
      await page.locator('#curric canvas').focus();
      for (const k of ['ArrowRight', 'ArrowRight', 'Enter', 'Escape']) await page.keyboard.press(k);
      await settle(page);
      assert.match(await output(page, 'curric'), /^Stage 2/);
    } finally { await close(); }
  });

  test('batch noise stays on the canvas at every setting', async () => {
    for (const width of [1440, 390]) {
      const { page, close } = await open('06-optimization', { width });
      try {
        const off = await page.evaluate(() => {
          const L = S.labs.find(l => l.root.id === 'batch'), dot = S.dot; let n = 0;
          S.dot = (ctx, x, y, ...r) => { if (x < 0 || y < 0 || x > L.W || y > L.H) n++; dot(ctx, x, y, ...r); };
          for (const re of [false, true]) for (let k = 0; k <= 6; k++) { L.set.re(re); L.set.k(k); L.render(); }
          return n;
        });
        assert.equal(off, 0);
      } finally { await close(); }
    }
  });

  test('cache size and mask counts match a direct calculation', async () => {
    let p = await open('03-attention');
    try {
      assert.match(await output(p.page, 'kv3d'), /^1 GiB .*released/);
      await button(p.page, 'kv3d', 'Llama 3 70B').click(); await settle(p.page);
      assert.match(await output(p.page, 'kv3d'), /^2\.5 GiB/);
      await button(p.page, 'kv3d', 'MHA').click(); await settle(p.page);
      assert.match(await output(p.page, 'kv3d'), /^20 GiB .*Hypothetical/);
    } finally { await p.close(); }
    p = await open('04-position');
    try {
      for (const [label, see] of [['Full causal', () => true], ['Chunked', (i, j) => i >> 3 === j >> 3], ['Sliding window', (i, j) => i - j < 8], ['Window + sinks', (i, j) => i - j < 6 || j < 2]]) {
        let seen = 0, far = 0;
        for (let i = 0; i < 16; i++) for (let j = 0; j <= i; j++) if (see(i, j)) { seen++; if (i - j >= 8) far++; }
        await button(p.page, 'scope', label).click(); await settle(p.page);
        assert.match(await output(p.page, 'scope'), new RegExp(`${far} of ${seen} visible pairs beyond`), label);
      }
    } finally { await p.close(); }
  });

  test('cluster sizing follows the published formulas', async () => {
    const { page, close } = await open('10-infrastructure');
    try {
      const need = (n, d, mfu, wk) => Math.ceil(6 * n * 1e9 * d * 1e12 / (720e12 * mfu / 100 * wk * 604800));
      assert.equal(need(3, 11, 30, 4), 379);
      assert.match(await output(page, 'gpus'), /^379 .*22% MFU/);
      await slide(page, 'gpus', 'Training time', 8);
      assert.match(await output(page, 'gpus'), new RegExp('^' + need(3, 11, 30, 8) + ' '));
      assert.match(await output(page, 'cluster'), /^192 .*2\.36M/);
      await button(page, 'cluster', 'TP 4').click(); await settle(page);
      assert.match(await output(page, 'cluster'), /^96 .*1\.18M/);
      assert.match(await output(page, 'roof'), /296 FLOPs per byte at the ridge/);
      await button(page, 'roof', 'FP8 (1,979 TFLOPs)').click(); await settle(page);
      assert.match(await output(page, 'roof'), /591 FLOPs per byte at the ridge/);
      assert.match(await output(page, 'amdahl'), /9\.8× .*10× /);
    } finally { await close(); }
  });
});
