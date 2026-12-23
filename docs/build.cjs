// Build helper for the ERIG project page (docs/index.html).
// Usage: node build.cjs            (reads index.src.html, writes index.html)
//
// The source files are plain HTML with three kinds of placeholders:
//   \( ... \)            inline math, rendered with KaTeX
//   \[ ... \]            display math, rendered with KaTeX
//   {{chart:<metric>}}   bar chart of one ResNet101 metric (data below)
//   {{qr:<url>}}         QR code as inline SVG
// Math is pre-rendered so that the output needs no JavaScript when printed.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const katex = require('./assets/vendor/katex/katex.min.js');

const src = process.argv[2] || path.join(__dirname, 'index.src.html');
const out = process.argv[3] || path.join(__dirname, 'index.html');

const macros = {
  '\\bm': '\\boldsymbol{#1}',
  '\\Softmax': '\\operatorname{Softmax}',
  '\\ERIG': '\\mathrm{ERIG}',
};
const decode = s => s.replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>');
function tex(source, displayMode) {
  return katex.renderToString(decode(source.trim()), {
    displayMode, output: 'html', throwOnError: true, strict: 'error', trust: false, macros,
  });
}

// ---------------------------------------------------------------------------
// Per-method means over the eleven backbones (six ImageNet, five Oxford-IIIT
// Pet), computed from the result tables of the paper. ISC, IoU and LINV-C are
// arithmetic means. MS and AS are geometric means. AS covers the six ImageNet
// backbones of the adversarial table. Keep in sync with the paper.
// ---------------------------------------------------------------------------
const SUP = '\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079';
function sci(v) {
  const [m, e] = v.toExponential(1).split('e-');
  return `${m}\u00d710\u207b${[...e].map(d => SUP[d]).join('')}`;
}
const METHODS = ['IG', 'GIG', 'BIG', 'SmoothGrad', 'IDGI', 'ERIG'];
const LOGFMT = v => (v < 1e-3 ? sci(v) : v.toFixed(3));
const CHARTS = {
  fidelity: {
    title: 'Fidelity', metric: 'ISC', better: '\u2191', log: false, max: 0.65,
    values: {IG: 0.4320, GIG: 0.4530, BIG: 0.3825, SmoothGrad: 0.2422, IDGI: 0.5985, ERIG: 0.6113},
    fmt: v => v.toFixed(3),
  },
  localization: {
    title: 'Localization', metric: 'IoU', better: '\u2191', log: false, max: 0.14,
    values: {IG: 0.0634, GIG: 0.0409, BIG: 0.0540, SmoothGrad: 0.1028, IDGI: 0.0145, ERIG: 0.1318},
    fmt: v => v.toFixed(3),
  },
  stability: {
    title: 'Stability', metric: 'MS', better: '\u2193 (log scale)', log: true, min: 1e-5, max: 1,
    values: {IG: 0.5363, GIG: 0.2452, BIG: 0.0835, SmoothGrad: 0.0762, IDGI: 0.0070, ERIG: 1.428e-4},
    fmt: LOGFMT,
  },
  noise: {
    title: 'Noise', metric: 'LINV-C', better: '\u2191', log: false, max: 19,
    values: {IG: 6.827, GIG: 7.669, BIG: 7.427, SmoothGrad: 8.938, IDGI: 9.928, ERIG: 18.50},
    fmt: v => v.toFixed(1),
  },
  // Stability slide. Both charts share one log scale so that they can be compared.
  random: {
    title: 'Random', metric: 'MS', better: '\u2193', log: true, min: 1e-5, max: 3,
    values: {IG: 0.5363, GIG: 0.2452, BIG: 0.0835, SmoothGrad: 0.0762, IDGI: 0.0070, ERIG: 1.428e-4},
    fmt: LOGFMT,
  },
  adversarial: {
    title: 'Adversarial', metric: 'AS', better: '\u2193', log: true, min: 1e-5, max: 3,
    methods: ['IG', 'IDGI', 'ERIG'],
    values: {IG: 1.458, IDGI: 0.0256, ERIG: 3.211e-4},
    fmt: LOGFMT,
  },
};

function chart(name) {
  const c = CHARTS[name];
  if (!c) throw new Error(`Unknown chart: ${name}`);
  const frac = v => c.log
    ? (Math.log10(v) - Math.log10(c.min)) / (Math.log10(c.max) - Math.log10(c.min))
    : v / c.max;
  const rows = (c.methods || METHODS).map(m => {
    const v = c.values[m];
    const w = Math.max(0.006, Math.min(1, frac(v))) * 100;
    const cls = m === 'ERIG' ? 'bar-row is-erig' : 'bar-row';
    return `<div class="${cls}"><span class="bar-label">${m}</span>` +
      `<span class="bar-track"><span class="bar-fill" style="--w:${(w / 100).toFixed(4)}"></span>` +
      `<span class="bar-value">${c.fmt(v)}</span></span></div>`;
  }).join('');
  return `<div class="bar-chart" data-chart="${name}"><div class="bar-head"><strong>${c.title}</strong>` +
    `<span>${c.metric} ${c.better}</span></div>${rows}</div>`;
}

// QR generator that ships inside npm (qrcode-terminal), so nothing is installed.
function qr(url) {
  const vendor = path.join(path.dirname(process.execPath), '..', 'lib', 'node_modules', 'npm',
    'node_modules', 'qrcode-terminal', 'vendor', 'QRCode');
  const QRCode = require(vendor);
  const QRErrorCorrectLevel = require(path.join(vendor, 'QRErrorCorrectLevel'));
  const code = new QRCode(-1, QRErrorCorrectLevel.M);
  code.addData(url);
  code.make();
  const n = code.getModuleCount();
  const quiet = 2;
  let d = '';
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      if (code.modules[r][c]) d += `M${c + quiet} ${r + quiet}h1v1h-1z`;
    }
  }
  const size = n + 2 * quiet;
  return `<svg class="qr" viewBox="0 0 ${size} ${size}" role="img" aria-label="QR code for ${url}" ` +
    `shape-rendering="crispEdges"><rect width="${size}" height="${size}" fill="#fff"/>` +
    `<path d="${d}" fill="#000"/></svg>`;
}

let counts = {math: 0, chart: 0, qr: 0};
let html = fs.readFileSync(src, 'utf8');
html = html.replace(/\\\[([\s\S]*?)\\\]/g, (_, s) => { counts.math++; return tex(s, true); });
html = html.replace(/\\\(([\s\S]*?)\\\)/g, (_, s) => { counts.math++; return tex(s, false); });
html = html.replace(/\{\{chart:([a-z]+)\}\}/g, (_, n) => { counts.chart++; return chart(n); });
html = html.replace(/\{\{qr:([^}]+)\}\}/g, (_, u) => { counts.qr++; return qr(u); });
// External links open in a new tab.
html = html.replace(/<a\b([^>]*\bhref="(?:https?:\/\/[^"]*|[^"]*\.pdf)"[^>]*)>/g, (m, attrs) =>
  /\b(target|download)\b/.test(attrs) ? m : `<a${attrs} target="_blank" rel="noopener">`);
let fig = 0;
html = html.replace(/<(figcaption|p class="cap")/g, (m) => `${m} data-fig="${++fig}"`);
html = html.replace('<!--generated-->',
  `<!-- Generated by shared/build.cjs from ${path.basename(src)}. Edit the source, not this file. -->`);
// Stamp the stylesheet, script and logo links with a hash of the file, so that browsers fetch a
// changed file at once instead of using their cached copy.
html = html.replace(/\b(href|src)="(assets\/(?:site\.css|site\.js|logos\/[^"?#]+))"/g, (m, attr, file) => {
  const full = path.join(__dirname, file);
  if (!fs.existsSync(full)) return m;
  const v = require('node:crypto').createHash('sha1').update(fs.readFileSync(full)).digest('hex').slice(0, 8);
  return `${attr}="${file}?v=${v}"`;
});

fs.writeFileSync(out, html);
console.log(`${path.basename(out)}: ${counts.math} formulas, ${counts.chart} charts, ${counts.qr} QR codes`);
