// pure-js inference for CommandWalkerActor + NavActor (float32 parity with pytorch)

import { clip } from '../util.js';

// math helpers

const softplus = (x) => (x > 20 ? x : Math.log1p(Math.exp(x)));
const invSoftplus = (y) => (y < 20 ? Math.log(Math.expm1(y)) : y + Math.log(-Math.expm1(-y)));
const lastDenseOut = (prog) => [...prog].reverse().find(op => op.op === 'dense').out;

// binary bundle parser

function parseBundle(buffer) {
  const u8 = new Uint8Array(buffer);
  if (String.fromCharCode(u8[0], u8[1], u8[2], u8[3]) !== 'SRLP') {
    throw new Error('invalid policy bundle');
  }

  const headerLen = new DataView(buffer).getUint32(8, true);
  const header = JSON.parse(new TextDecoder().decode(u8.subarray(12, 12 + headerLen)));
  const base = 12 + headerLen;
  const f32 = (off, n) => new Float32Array(buffer, base + off, n);

  const nets = {};
  let maxWidth = 0;

  for (const [name, prog] of Object.entries(header.nets)) {
    nets[name] = prog.map(op => {
      if (op.op === 'dense') {
        maxWidth = Math.max(maxWidth, op.in, op.out);
        return { op: 'dense', in: op.in, out: op.out, w: f32(op.w, op.in * op.out), b: f32(op.b, op.out) };
      }
      if (op.op === 'ln') return { op: 'ln', n: op.n, g: f32(op.g, op.n), eps: op.eps ?? 1e-5 };
      return { op: op.op };
    });
  }

  const w = header.walker;
  return {
    header,
    nets,
    maxWidth,
    obsMean: f32(w.obs_mean, w.dim_proprio),
    obsStd: f32(w.obs_std, w.dim_proprio),
  };
}

// mlp runner

class NetRunner {
  constructor(nets, maxWidth) {
    this.nets = nets;
    this.bufA = new Float32Array(maxWidth);
    this.bufB = new Float32Array(maxWidth);
  }

  run(name, input, out) {
    let cur = this.bufA, nxt = this.bufB;
    let n = input.length;
    for (let i = 0; i < n; i++) cur[i] = input[i];

    for (const op of this.nets[name]) {
      if (op.op === 'dense') {
        const W = op.w, B = op.b, N = op.in, M = op.out;
        for (let o = 0; o < M; o++) {
          let a0 = 0, a1 = 0, a2 = 0, a3 = 0, i = 0;
          const r = o * N;
          for (; i + 3 < N; i += 4) {
            a0 += W[r + i] * cur[i];
            a1 += W[r + i + 1] * cur[i + 1];
            a2 += W[r + i + 2] * cur[i + 2];
            a3 += W[r + i + 3] * cur[i + 3];
          }
          for (; i < N; i++) a0 += W[r + i] * cur[i];
          nxt[o] = a0 + a1 + a2 + a3 + B[o];
        }
        [cur, nxt] = [nxt, cur];
        n = M;
      } else if (op.op === 'ln') {
        let mean = 0;
        for (let i = 0; i < n; i++) mean += cur[i];
        mean /= n;

        let sq = 0;
        for (let i = 0; i < n; i++) { const d = cur[i] - mean; sq += d * d; }
        const inv = 1 / Math.sqrt(sq / n + op.eps);
        for (let i = 0; i < n; i++) cur[i] = (cur[i] - mean) * inv * op.g[i];
      } else if (op.op === 'silu') {
        for (let i = 0; i < n; i++) cur[i] = cur[i] / (1 + Math.exp(-cur[i]));
      } else if (op.op === 'tanh') {
        for (let i = 0; i < n; i++) cur[i] = Math.tanh(cur[i]);
      }
    }

    const dst = out || new Float32Array(n);
    for (let i = 0; i < n; i++) dst[i] = cur[i];
    return dst;
  }
}

// policy container

export class MicroDuckPolicies {
  constructor(buffer) {
    const b = parseBundle(buffer);
    this.header = b.header;
    this.wCfg = b.header.walker;
    this.nCfg = b.header.nav;
    this.hasNav = !!b.nets.nav_actor;
    this.obsMean = b.obsMean;
    this.obsStd = b.obsStd;
    this.runner = new NetRunner(b.nets, b.maxWidth);

    const { obs_window: W_OBS, dim_proprio: D_OBS, action_window: W_ACT, dim_action: D_ACT } = this.wCfg;
    const pDim = lastDenseOut(b.nets.walker_proprio_enc);
    const cDim = lastDenseOut(b.nets.walker_cmd_enc);

    this.obsFrames = new Float32Array(W_OBS * D_OBS);
    this.obsValid = new Uint8Array(W_OBS);
    this.actFrames = new Float32Array(W_ACT * D_ACT);
    this.actValid = new Uint8Array(W_ACT);

    this.normObs = new Float32Array(D_OBS);
    this.proprioIn = new Float32Array(W_OBS * D_OBS + W_ACT * D_ACT);
    this.cmdScaled = new Float32Array(2);
    this.headIn = new Float32Array(pDim + cDim);
    this.pEmb = this.headIn.subarray(0, pDim);
    this.cEmb = this.headIn.subarray(pDim, pDim + cDim);
    this.walkerOut = new Float32Array(D_ACT);
    this.navFeat = new Float32Array(14);
    this.navRaw = new Float32Array(4);
    this.rawInitConc = this.nCfg ? invSoftplus(this.nCfg.init_conc) : 0;

    this.resetWalker();
  }

  resetWalker() {
    this.obsFrames.fill(0);
    this.obsValid.fill(0);
    this.actFrames.fill(0);
    this.actValid.fill(0);
  }

  // 50 hz supermimic walker

  stepWalker(proprio, vx, w) {
    const { obs_window: W_OBS, dim_proprio: D_OBS, action_window: W_ACT, dim_action: D_ACT } = this.wCfg;

    for (let i = 0; i < D_OBS; i++) this.normObs[i] = (proprio[i] - this.obsMean[i]) / this.obsStd[i];

    this.obsFrames.copyWithin(0, D_OBS);
    this.obsFrames.set(this.normObs, (W_OBS - 1) * D_OBS);
    this.obsValid.copyWithin(0, 1);
    this.obsValid[W_OBS - 1] = 1;

    // replicate-pad leading invalid observation slots
    const firstValid = this.obsValid.indexOf(1);
    const anchorOff = (firstValid < 0 ? W_OBS - 1 : firstValid) * D_OBS;
    for (let s = 0; s < W_OBS; s++) {
      const dst = s * D_OBS;
      const src = this.obsValid[s] ? dst : anchorOff;
      for (let i = 0; i < D_OBS; i++) this.proprioIn[dst + i] = this.obsFrames[src + i];
    }

    // zero-pad lagged action history
    const actBase = W_OBS * D_OBS;
    for (let s = 0; s < W_ACT; s++) {
      const dst = actBase + s * D_ACT;
      if (this.actValid[s]) {
        const src = s * D_ACT;
        for (let i = 0; i < D_ACT; i++) this.proprioIn[dst + i] = this.actFrames[src + i];
      } else {
        this.proprioIn.fill(0, dst, dst + D_ACT);
      }
    }

    this.cmdScaled[0] = vx / this.wCfg.vx_max;
    this.cmdScaled[1] = w / this.wCfg.w_max;

    this.runner.run('walker_proprio_enc', this.proprioIn, this.pEmb);
    this.runner.run('walker_cmd_enc', this.cmdScaled, this.cEmb);
    const act = this.runner.run('walker_head', this.headIn, this.walkerOut);

    this.actFrames.copyWithin(0, D_ACT);
    this.actFrames.set(act, (W_ACT - 1) * D_ACT);
    this.actValid.copyWithin(0, 1);
    this.actValid[W_ACT - 1] = 1;

    return act;
  }

  // 2 hz survival-rl waypoint navigator

  stepNav(navState, gx, gy, openFloorAnchor = false) {
    const cfg = this.nCfg;
    const ps = cfg.pos_scale;
    const cy = navState[2], sy = navState[3];
    let sx = navState[0], syPos = navState[1], ex = gx, ey = gy;

    if (openFloorAnchor) {
      const dx0 = gx - sx, dy0 = gy - syPos;
      const d0 = Math.hypot(dx0, dy0);
      const sc = d0 > 1e-6 ? Math.min(d0, cfg.open_floor_max_r) / d0 : 0;
      [sx, syPos] = cfg.open_floor_anchor;
      ex = sx + dx0 * sc;
      ey = syPos + dy0 * sc;
    }

    const dx = ex - sx, dy = ey - syPos;
    const f = this.navFeat;
    f[0] = sx / ps;
    f[1] = syPos / ps;
    f[2] = cy;
    f[3] = sy;
    f[4] = navState[4] / 0.25;
    f[5] = navState[5] / 0.25;
    f[6] = navState[6] / 1.5;
    f[7] = navState[7];
    f[8] = navState[8] / 0.12;
    f[9] = ex / ps;
    f[10] = ey / ps;
    f[11] = (cy * dx + sy * dy) / ps;
    f[12] = (-sy * dx + cy * dy) / ps;
    f[13] = Math.sqrt(dx * dx + dy * dy + 1e-8) / ps;

    const raw = this.runner.run('nav_actor', f, this.navRaw);

    // unimodal beta distribution mean (matches mean_conc_beta.Beta)
    const eps = cfg.eps;
    const act = [0, 0];
    for (let d = 0; d < 2; d++) {
      let u = clip(0.5 * (Math.tanh(raw[2 * d]) + 1), eps * 0.5, 1 - eps * 0.5);
      const floor = Math.min(cfg.max_unimodal_floor, 1 / Math.min(u, 1 - u));
      const conc = softplus(raw[2 * d + 1] + this.rawInitConc) + floor;
      const bound = Math.min(0.5, (1 + eps) / Math.max(2, conc));
      act[d] = -1 + 2 * clip(u, bound, 1 - bound);
    }

    return {
      action: act,
      cmd: [
        clip(0.5 * (act[0] + 1) * cfg.vx_max, 0, cfg.vx_max),
        clip(act[1] * cfg.w_max, -cfg.w_max, cfg.w_max),
      ],
    };
  }
}
