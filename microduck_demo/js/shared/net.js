// Shared pure-JS float32 inference primitives + 50 Hz SuperMimic CommandWalkerRuntime
// Supports MLP, NormedMLP, ResidualNormedMLP (res_push/res_add), LayerNorm, RMSNorm, SiLU, Tanh

export const softplus = (x) => (x > 20 ? x : Math.log1p(Math.exp(x)));
export const invSoftplus = (y) => (y < 20 ? Math.log(Math.expm1(y)) : y + Math.log(-Math.expm1(-y)));
export const silu = (x) => x / (1 + Math.exp(-x));
export const lastDenseOut = (prog) => [...prog].reverse().find(op => op.op === 'dense').out;

export function layerNormInPlace(arr, off, n, gamma, eps) {
  let mean = 0;
  for (let i = 0; i < n; i++) mean += arr[off + i];
  mean /= n;
  let sq = 0;
  for (let i = 0; i < n; i++) { const d = arr[off + i] - mean; sq += d * d; }
  const inv = 1 / Math.sqrt(sq / n + eps);
  for (let i = 0; i < n; i++) arr[off + i] = (arr[off + i] - mean) * inv * gamma[i];
}

export function rmsNormInPlace(arr, off, n, gamma, eps) {
  let sq = 0;
  for (let i = 0; i < n; i++) { const v = arr[off + i]; sq += v * v; }
  const inv = 1 / Math.sqrt(sq / n + eps);
  for (let i = 0; i < n; i++) arr[off + i] = arr[off + i] * inv * gamma[i];
}

export function denseVec(W, B, inp, inpOff, N, out, outOff, M) {
  for (let o = 0; o < M; o++) {
    let a0 = 0, a1 = 0, a2 = 0, a3 = 0, i = 0;
    const r = o * N;
    for (; i + 3 < N; i += 4) {
      a0 += W[r + i] * inp[inpOff + i];
      a1 += W[r + i + 1] * inp[inpOff + i + 1];
      a2 += W[r + i + 2] * inp[inpOff + i + 2];
      a3 += W[r + i + 3] * inp[inpOff + i + 3];
    }
    for (; i < N; i++) a0 += W[r + i] * inp[inpOff + i];
    out[outOff + o] = a0 + a1 + a2 + a3 + (B ? B[o] : 0);
  }
}

export function parseBinaryBundle(buffer, expectedMagic) {
  const u8 = new Uint8Array(buffer);
  const magic = String.fromCharCode(u8[0], u8[1], u8[2], u8[3]);
  if (expectedMagic && magic !== expectedMagic) {
    throw new Error(`invalid policy bundle (got ${magic}, expected ${expectedMagic})`);
  }
  const headerLen = new DataView(buffer).getUint32(8, true);
  const header = JSON.parse(new TextDecoder().decode(u8.subarray(12, 12 + headerLen)));
  const base = 12 + headerLen;
  const f32 = (off, n) => new Float32Array(buffer, base + off, n);

  const hydrateOp = (op) => {
    if (op.op === 'dense') return { op: 'dense', in: op.in, out: op.out, w: f32(op.w, op.in * op.out), b: f32(op.b, op.out) };
    if (op.op === 'ln') return { op: 'ln', n: op.n, g: f32(op.g, op.n), eps: op.eps ?? 1e-5 };
    if (op.op === 'rmsnorm') return { op: 'rmsnorm', n: op.n, g: f32(op.g, op.n), eps: op.eps ?? 1.1920929e-7 };
    return { op: op.op };
  };

  const nets = {};
  let maxWidth = 0;
  for (const [name, prog] of Object.entries(header.nets)) {
    nets[name] = prog.map(op => {
      const h = hydrateOp(op);
      if (h.op === 'dense') maxWidth = Math.max(maxWidth, h.in, h.out);
      return h;
    });
  }

  const w = header.walker;
  return {
    header,
    nets,
    maxWidth,
    f32,
    hydrateOp,
    obsMean: f32(w.obs_mean, w.dim_proprio),
    obsStd: f32(w.obs_std, w.dim_proprio),
  };
}

export class NetRunner {
  constructor(nets, maxWidth) {
    this.nets = nets;
    this.bufA = new Float32Array(maxWidth);
    this.bufB = new Float32Array(maxWidth);
    this.resBuf = new Float32Array(maxWidth);
  }

  run(name, input, out) {
    let cur = this.bufA, nxt = this.bufB;
    let n = input.length;
    for (let i = 0; i < n; i++) cur[i] = input[i];

    for (const op of this.nets[name]) {
      if (op.op === 'dense') {
        denseVec(op.w, op.b, cur, 0, op.in, nxt, 0, op.out);
        [cur, nxt] = [nxt, cur];
        n = op.out;
      } else if (op.op === 'ln') {
        layerNormInPlace(cur, 0, n, op.g, op.eps);
      } else if (op.op === 'rmsnorm') {
        rmsNormInPlace(cur, 0, n, op.g, op.eps);
      } else if (op.op === 'silu') {
        for (let i = 0; i < n; i++) cur[i] = silu(cur[i]);
      } else if (op.op === 'tanh') {
        for (let i = 0; i < n; i++) cur[i] = Math.tanh(cur[i]);
      } else if (op.op === 'res_push') {
        for (let i = 0; i < n; i++) this.resBuf[i] = cur[i];
      } else if (op.op === 'res_add') {
        for (let i = 0; i < n; i++) cur[i] += this.resBuf[i];
      }
    }

    const dst = out || new Float32Array(n);
    for (let i = 0; i < n; i++) dst[i] = cur[i];
    return dst;
  }
}

// Shared 50 Hz SuperMimic bipedal walker policy runtime

export class WalkerRuntime {
  constructor(bundle) {
    this.header = bundle.header;
    this.wCfg = bundle.header.walker;
    this.obsMean = bundle.obsMean;
    this.obsStd = bundle.obsStd;
    this.runner = new NetRunner(bundle.nets, Math.max(bundle.maxWidth, 256));

    const { obs_window: W_OBS, dim_proprio: D_OBS, action_window: W_ACT, dim_action: D_ACT } = this.wCfg;
    const pDim = lastDenseOut(bundle.nets.walker_proprio_enc);
    const cDim = lastDenseOut(bundle.nets.walker_cmd_enc);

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

    this.resetWalker();
  }

  resetWalker() {
    this.obsFrames.fill(0);
    this.obsValid.fill(0);
    this.actFrames.fill(0);
    this.actValid.fill(0);
  }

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
}
