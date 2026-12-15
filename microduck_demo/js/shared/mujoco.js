import { fetchBuffer } from './util.js';

// Shared MuJoCo 3.7 WASM loader & thin MjSim wrapper

let modulePromise = null;

export function loadMuJoCo(base = new URL('../../vendor/mujoco/', import.meta.url).href) {
  if (!modulePromise) {
    modulePromise = Promise.all([import(`${base}mujoco370.js`), fetchBuffer(`${base}mujoco370.wasm.gz`)])
      .then(([{ default: factory }, wasm]) => factory({ wasmBinary: wasm }));
    modulePromise.catch(() => { modulePromise = null; });
  }
  return modulePromise;
}

const PTR = {
  qpos: 0, qvel: 1, ctrl: 2, sensordata: 3,
  site_xmat: 5, mocap_pos: 6, xpos: 8, timestep: 16,
};

export class MjSim {
  constructor(M, mjb) {
    this.M = M;
    const p = M._malloc(mjb.length);
    M.HEAPU8.set(mjb, p);
    const ok = M._mjl_load(p, mjb.length);
    M._free(p);
    if (!ok) throw new Error('mujoco load failed: ' + M.UTF8ToString(M._mjl_lastwarn()));

    [this.nq, this.nv, this.nu, this.nsensordata, this.nsite, this.nmocap, this.ngeom, this.nbody] =
      [0, 1, 2, 3, 4, 5, 6, 7].map(i => M._mjl_dim(i));
    this.views();
  }

  views() {
    const M = this.M;
    const view = (k, n) => new Float64Array(M.HEAPF64.buffer, M._mjl_ptr(PTR[k]), n);
    this.buffer = M.HEAPF64.buffer;
    this.qpos = view('qpos', this.nq);
    this.qvel = view('qvel', this.nv);
    this.ctrl = view('ctrl', this.nu);
    this.sensordata = view('sensordata', this.nsensordata);
    this.site_xmat = view('site_xmat', this.nsite * 9);
    this.mocap_pos = view('mocap_pos', this.nmocap * 3);
    this.xpos = view('xpos', this.nbody * 3);
    this.timestep = view('timestep', 1);
  }

  check() {
    if (this.M.HEAPF64.buffer !== this.buffer) this.views();
    return this;
  }

  reset() { this.M._mjl_reset(); this.check(); }
  forward() { this.M._mjl_forward(); this.check(); }

  step(n) {
    const bad = this.M._mjl_step(n);
    this.check();
    return bad;
  }
}
