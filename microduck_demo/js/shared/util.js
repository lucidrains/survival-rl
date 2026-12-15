// Shared helpers for MicroDuck MuJoCo WASM + Three.js interactive demos

export const clip = (x, lo, hi) => Math.min(Math.max(x, lo), hi);
export const pointerVerb = () => matchMedia('(pointer: coarse)').matches ? 'Tap' : 'Click';
export const yawOf = (q) => Math.atan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] * q[5] + q[6] * q[6]));

const darkScheme = () => matchMedia('(prefers-color-scheme: dark)');
export const isDark = () => darkScheme().matches;
export const onThemeChange = (fn) => darkScheme().addEventListener('change', fn);

// pose interpolation (linear XYZ/joints + shortest-arc quaternion)

export function interpQpos(prev, cur, u, out) {
  for (let i = 0; i < 3; i++) out[i] = prev[i] + (cur[i] - prev[i]) * u;
  const sgn = prev[3] * cur[3] + prev[4] * cur[4] + prev[5] * cur[5] + prev[6] * cur[6] < 0 ? -1 : 1;
  const qw = prev[3] + (sgn * cur[3] - prev[3]) * u;
  const qx = prev[4] + (sgn * cur[4] - prev[4]) * u;
  const qy = prev[5] + (sgn * cur[5] - prev[5]) * u;
  const qz = prev[6] + (sgn * cur[6] - prev[6]) * u;
  const inv = 1 / (Math.hypot(qw, qx, qy, qz) || 1);
  out[3] = qw * inv; out[4] = qx * inv; out[5] = qy * inv; out[6] = qz * inv;
  for (let i = 7; i < cur.length; i++) out[i] = prev[i] + (cur[i] - prev[i]) * u;
  return out;
}

// network & gzip

const jsonCache = new Map();

export function fetchJSON(url, { cache = true } = {}) {
  if (!cache) {
    return fetch(url).then(r => {
      if (!r.ok) throw new Error(`${url}: ${r.status}`);
      return r.json();
    });
  }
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

// animation loop & retina 2d canvas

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
  const pw = Math.max(1, Math.round(W * dpr)), ph = Math.max(1, Math.round(H * dpr));
  if (cv.width !== pw || cv.height !== ph) { cv.width = pw; cv.height = ph; }
  const x = cv.getContext('2d');
  x.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { x, W, H };
}

// dom helpers

export function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else if (k === 'checked') e.checked = !!v;
    else if (k === 'value') e.value = String(v);
    else e.setAttribute(k, v === true ? '' : String(v));
  }
  for (const k of kids) if (k != null && k !== false) e.append(k);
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
