// packs raw visual meshes into meshopt-compressed meshes.bin.gz + model.json
// usage: node microduck_demo/tools/pack_meshes.mjs <spec.json> <raw.bin> <meshopt_dir> <out_dir>

import fs from 'fs';
import path from 'path';
import zlib from 'zlib';
import { pathToFileURL } from 'url';

const MAX_FACES = 1800;

const [specPath, rawPath, meshoptDir, outDir] = process.argv.slice(2);
const importLocal = (file) => import(pathToFileURL(path.join(meshoptDir, file)).href);

const { MeshoptEncoder } = await importLocal('meshopt_encoder.js');
await MeshoptEncoder.ready;

let MeshoptSimplifier = null;
try {
  ({ MeshoptSimplifier } = await importLocal('meshopt_simplifier.js'));
  await MeshoptSimplifier.ready;
} catch {}

const model = JSON.parse(fs.readFileSync(specPath, 'utf8'));
const raw = new Uint8Array(fs.readFileSync(rawPath));
const slice = (Type, at, n) => new Type(raw.slice(at, at + n * Type.BYTES_PER_ELEMENT).buffer);

const parts = [];
let offset = 0;

function add(u8) {
  const at = offset;
  parts.push(Buffer.from(u8.buffer, u8.byteOffset, u8.length));
  offset += u8.length;

  const pad = (4 - (u8.length % 4)) % 4;
  if (pad) {
    parts.push(Buffer.alloc(pad));
    offset += pad;
  }
  return { offset: at, bytes: u8.length };
}

let totalIn = 0;
let totalOut = 0;

const meshes = model.meshes.map(({ nv, nf, raw: at }) => {
  totalIn += nf;
  const pos = slice(Float32Array, at, 3 * nv);
  const nrm = slice(Float32Array, at + 12 * nv, 3 * nv);
  let idx = slice(Uint32Array, at + 24 * nv, 3 * nf);

  if (MeshoptSimplifier && nf > MAX_FACES) {
    const [simplified] = MeshoptSimplifier.simplify(idx, pos, 3, MAX_FACES * 3, 0.01);
    if (simplified?.length >= 12) idx = simplified;
  }

  const outNf = idx.length / 3;
  totalOut += outNf;

  const [remap, unique] = MeshoptEncoder.reorderMesh(idx, true, true);
  const P = new Float32Array(3 * unique);
  const N = new Float32Array(4 * unique);

  for (let i = 0; i < nv; i++) {
    const r = remap[i];
    if (r === 0xffffffff) continue;
    P.set(pos.subarray(3 * i, 3 * i + 3), 3 * r);
    N.set(nrm.subarray(3 * i, 3 * i + 3), 4 * r);
  }

  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < unique; i++) {
    for (let k = 0; k < 3; k++) {
      const v = P[3 * i + k];
      if (v < lo[k]) lo[k] = v;
      if (v > hi[k]) hi[k] = v;
    }
  }

  const scale = lo.map((l, k) => Math.max(hi[k] - l, 1e-9) / 16383);
  const Q = new Uint16Array(4 * unique);
  for (let i = 0; i < unique; i++) {
    for (let k = 0; k < 3; k++) Q[4 * i + k] = Math.round((P[3 * i + k] - lo[k]) / scale[k]);
  }

  return {
    nv: unique,
    nf: outNf,
    lo: lo.map(v => +v.toFixed(7)),
    scale,
    pos: add(MeshoptEncoder.encodeVertexBuffer(new Uint8Array(Q.buffer), unique, 8)),
    nrm: add(MeshoptEncoder.encodeVertexBuffer(MeshoptEncoder.encodeFilterOct(N, unique, 4, 8), unique, 4)),
    idx: add(MeshoptEncoder.encodeIndexBuffer(new Uint8Array(idx.buffer), 3 * outNf, 4)),
  };
});

fs.mkdirSync(outDir, { recursive: true });
const gz = zlib.gzipSync(Buffer.concat(parts), { level: 9 });
fs.writeFileSync(path.join(outDir, 'meshes.bin.gz'), gz);
fs.writeFileSync(path.join(outDir, 'model.json'), JSON.stringify({ ...model, meshes }));
console.log(`packed ${meshes.length} meshes: ${totalIn} -> ${totalOut} faces (${(gz.length / 1024).toFixed(1)} KB gz)`);
