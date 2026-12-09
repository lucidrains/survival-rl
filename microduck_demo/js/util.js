// helpers

export const clip = (x, lo, hi) => Math.min(Math.max(x, lo), hi);
export const pointerVerb = () => matchMedia('(pointer: coarse)').matches ? 'Tap' : 'Click';

const darkScheme = () => matchMedia('(prefers-color-scheme: dark)');
export const isDark = () => darkScheme().matches;
export const onThemeChange = (fn) => darkScheme().addEventListener('change', fn);

// network & gzip

const jsonCache = new Map();

export function fetchJSON(url) {
  if (!jsonCache.has(url)) {
    const p = fetch(url).then(r => {
      if (!r.ok) throw new Error(`${url}: ${r.status}`);
      return r.json();
    });
    p.catch(() => { if (jsonCache.get(url) === p) jsonCache.delete(url); });
    jsonCache.set(url, p);
  }
  return jsonCache.get(url);
}

async function gunzip(buf) {
  const b = new Uint8Array(buf);
  if (b.length < 2 || b[0] !== 0x1f || b[1] !== 0x8b) return buf;
  return new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}

export async function fetchBuffer(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return gunzip(await r.arrayBuffer());
}

// loop & canvas

export function animate(frame) {
  let last = performance.now();
  const seen = new Set();

  const tick = (now) => {
    const dt = clip((now - last) / 1000, 0, 0.1);
    last = now;
    try { frame(dt, now); }
    catch (err) {
      if (!seen.has(String(err))) { seen.add(String(err)); console.error(err); }
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

export function canvas2d(cv, W = cv.clientWidth, H = cv.clientHeight) {
  const dpr = Math.min(2, devicePixelRatio || 1);
  const pw = Math.round(W * dpr), ph = Math.round(H * dpr);
  if (cv.width !== pw || cv.height !== ph) { cv.width = pw; cv.height = ph; }
  const x = cv.getContext('2d');
  x.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { x, W, H };
}

// dom

export function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else e.setAttribute(k, v === true ? '' : v);
  }
  for (const k of kids) if (k != null) e.append(k);
  return e;
}

export function button(text, onClick, attrs = {}) {
  const b = el('button', { type: 'button', text, ...attrs });
  b.addEventListener('click', onClick);
  return b;
}

export function row(label, ...kids) {
  return el('div', { class: 'row' }, el('span', { text: label }), ...kids);
}

export function segmented(items, value, onChange, { small = false, label = '' } = {}) {
  const root = el('div', { class: small ? 'seg small' : 'seg', role: 'radiogroup', 'aria-label': label });
  const btns = items.map(it => {
    const b = button(it.label, () => { set(it.value); onChange(it.value); }, {
      role: 'radio', 'aria-checked': String(it.value === value), title: it.title,
    });
    root.append(b);
    return b;
  });
  const set = (v) => items.forEach((it, i) => btns[i].setAttribute('aria-checked', String(it.value === v)));
  return { el: root, set };
}
