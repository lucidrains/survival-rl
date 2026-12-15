// Pure-JS float32 inference for StereoVisionApartmentActor (VisionSimba + deep ResidualNormedMLP)
// Shares NetRunner & 50 Hz SuperMimic WalkerRuntime with microduck_demo

import { clip } from '../shared/util.js';
import {
  parseBinaryBundle,
  WalkerRuntime,
  softplus,
  invSoftplus,
  silu,
  lastDenseOut,
  layerNormInPlace,
  rmsNormInPlace,
  denseVec,
} from '../shared/net.js';

// Exact float32 multi-view VisionSimba encoder matching x_mlps_pytorch.VisionSimba
class StereoVisionSimbaRunner {
  constructor(v) {
    this.v = v;
    const H = v.height, W = v.width, D = v.dim;
    this.H = H;
    this.W = W;
    this.H2 = H >> 1;
    this.W2 = W >> 1;
    this.H4 = H >> 2;
    this.W4 = W >> 2;
    this.nTok = this.H4 * this.W4;
    this.dimProj = v.projFc.out;

    // Precompute CoordConv [-1, 1] x, y grids matching AppendCoords (meshgrid xy)
    this.coordX = new Float32Array(H * W);
    this.coordY = new Float32Array(H * W);
    for (let y = 0; y < H; y++) {
      const ny = H > 1 ? -1 + 2 * (y / (H - 1)) : 0;
      for (let x = 0; x < W; x++) {
        const nx = W > 1 ? -1 + 2 * (x / (W - 1)) : 0;
        this.coordX[y * W + x] = nx;
        this.coordY[y * W + x] = ny;
      }
    }

    this.in5 = new Float32Array(v.in_ch * H * W);
    this.convOut = new Float32Array(D * this.H2 * this.W2);
    this.tokens = new Float32Array(this.nTok * D);
    this.tmpTok = new Float32Array(D);
    this.tmpHid = new Float32Array(v.blocks[0].fc1.out);
    this.tmpOut = new Float32Array(D);
    this.projFlat = new Float32Array(this.nTok * this.dimProj);
    this.visOut = new Float32Array(v.views * v.pool_out);
  }

  // stereoCHW: array of v.views Float32Arrays each (3 * H * W) in [-1, 1]
  encode(stereoCHW) {
    const v = this.v;
    const { H, W, H2, W2, H4, W4, nTok, dimProj } = this;
    const D = v.dim, inCh = v.in_ch, k = v.k;
    const HW = H * W, kk = k * k, wPerOc = inCh * kk;

    for (let vi = 0; vi < v.views; vi++) {
      this.in5.set(stereoCHW[vi], 0);
      if (inCh >= 5) {
        this.in5.set(this.coordX, 3 * HW);
        this.in5.set(this.coordY, 4 * HW);
      }

      // Conv2d(inCh -> D, k=3, stride=2, pad=1) + SiLU
      const sw = v.stemW, sb = v.stemB;
      const pad = (k - 1) >> 1;
      for (let oc = 0; oc < D; oc++) {
        const ocOff = oc * H2 * W2;
        const wOcOff = oc * wPerOc;
        const bias = sb[oc];
        for (let oy = 0; oy < H2; oy++) {
          const iy0 = oy * 2 - pad;
          for (let ox = 0; ox < W2; ox++) {
            const ix0 = ox * 2 - pad;
            let acc = bias;
            for (let ic = 0; ic < inCh; ic++) {
              const icBase = ic * HW;
              const wIc = wOcOff + ic * kk;
              for (let ky = 0; ky < k; ky++) {
                const iy = iy0 + ky;
                if (iy < 0 || iy >= H) continue;
                const rowBase = icBase + iy * W;
                const wRow = wIc + ky * k;
                for (let kx = 0; kx < k; kx++) {
                  const ix = ix0 + kx;
                  if (ix < 0 || ix >= W) continue;
                  acc += sw[wRow + kx] * this.in5[rowBase + ix];
                }
              }
            }
            this.convOut[ocOff + oy * W2 + ox] = silu(acc);
          }
        }
      }

      // MaxPool2d(2, stride=2) -> channels-last (H4 * W4, D)
      for (let py = 0; py < H4; py++) {
        for (let px = 0; px < W4; px++) {
          const tokOff = (py * W4 + px) * D;
          const y0 = py * 2, x0 = px * 2;
          for (let c = 0; c < D; c++) {
            const cb = c * H2 * W2;
            const m0 = Math.max(this.convOut[cb + y0 * W2 + x0], this.convOut[cb + y0 * W2 + x0 + 1]);
            const m1 = Math.max(this.convOut[cb + (y0 + 1) * W2 + x0], this.convOut[cb + (y0 + 1) * W2 + x0 + 1]);
            this.tokens[tokOff + c] = Math.max(m0, m1);
          }
        }
      }

      // stem_norm + view_embed + N Simba residual blocks + proj
      const veOff = vi * D;
      for (let t = 0; t < nTok; t++) {
        const off = t * D;
        layerNormInPlace(this.tokens, off, D, v.stemNorm.g, v.stemNorm.eps);
        for (let c = 0; c < D; c++) this.tokens[off + c] += v.viewEmbed[veOff + c];

        for (const blk of v.blocks) {
          for (let c = 0; c < D; c++) this.tmpTok[c] = this.tokens[off + c];
          layerNormInPlace(this.tmpTok, 0, D, blk.norm.g, blk.norm.eps);
          denseVec(blk.fc1.w, blk.fc1.b, this.tmpTok, 0, D, this.tmpHid, 0, blk.fc1.out);
          for (let h = 0; h < blk.fc1.out; h++) this.tmpHid[h] = silu(this.tmpHid[h]);
          denseVec(blk.fc2.w, blk.fc2.b, this.tmpHid, 0, blk.fc1.out, this.tmpOut, 0, D);
          for (let c = 0; c < D; c++) this.tokens[off + c] += this.tmpOut[c];
        }

        for (let c = 0; c < D; c++) this.tmpTok[c] = this.tokens[off + c];
        layerNormInPlace(this.tmpTok, 0, D, v.projNorm0.g, v.projNorm0.eps);
        const pOff = t * dimProj;
        denseVec(v.projFc.w, v.projFc.b, this.tmpTok, 0, D, this.projFlat, pOff, dimProj);
        layerNormInPlace(this.projFlat, pOff, dimProj, v.projNorm1.g, v.projNorm1.eps);
        for (let c = 0; c < dimProj; c++) this.projFlat[pOff + c] = silu(this.projFlat[pOff + c]);
      }

      // InterpolatedSpatialPool (pool_weight = 0.0 -> pure spatial NormedLinear * scale + bias)
      denseVec(v.poolW, v.poolB, this.projFlat, 0, v.pool_in, this.visOut, vi * v.pool_out, v.pool_out);
    }

    rmsNormInPlace(this.visOut, 0, this.visOut.length, v.visNorm.g, v.visNorm.eps);
    return this.visOut;
  }
}

export class MicroDuckApartmentPolicies extends WalkerRuntime {
  constructor(buffer) {
    const b = parseBinaryBundle(buffer, 'SRLA');
    super(b);

    let vision = null;
    if (b.header.vision) {
      const v = b.header.vision;
      vision = {
        ...v,
        stemW: b.f32(v.stem_w, v.dim * v.in_ch * v.k * v.k),
        stemB: b.f32(v.stem_b, v.dim),
        stemNorm: b.hydrateOp(v.stem_norm),
        viewEmbed: b.f32(v.view_embed, v.views * v.dim),
        blocks: v.blocks.map(blk => ({
          norm: b.hydrateOp(blk.norm),
          fc1: b.hydrateOp(blk.fc1),
          fc2: b.hydrateOp(blk.fc2),
        })),
        projNorm0: b.hydrateOp(v.proj_norm0),
        projFc: b.hydrateOp(v.proj_fc),
        projNorm1: b.hydrateOp(v.proj_norm1),
        poolW: b.f32(v.pool_w, v.pool_out * v.pool_in),
        poolB: b.f32(v.pool_b, v.pool_out),
        visNorm: b.hydrateOp(v.vis_norm),
      };
    }

    this.vCfg = b.header.vision;
    this.nCfg = b.header.nav;
    this.hasNav = !!(vision && b.nets.nav_head);
    this.visionRunner = vision ? new StereoVisionSimbaRunner(vision) : null;

    const isDetV2 = this.nCfg?.actor_type === 'det_tanh_v2';
    const stateInDim = isDetV2 ? 16 : 10;
    const stateEmbDim = b.nets.nav_state_enc ? lastDenseOut(b.nets.nav_state_enc) : 128;
    const headOutDim = b.nets.nav_head ? lastDenseOut(b.nets.nav_head) : 2;
    this.navStateIn = new Float32Array(stateInDim);
    this.navStateEmb = new Float32Array(stateEmbDim);
    const visDim = vision ? (vision.views * vision.pool_out) : 128;
    this.navJointIn = new Float32Array(visDim + stateEmbDim);
    this.navRaw = new Float32Array(headOutDim);
    this.rawInitConc = this.nCfg ? invSoftplus(this.nCfg.init_conc) : 0;
  }

  // 2 Hz Stereo VisionSimba apartment navigator (ZERO LiDAR — stereo RGB + proprio + pose + goal)
  stepNavStereo(kin, stereoCHW, gx, gy) {
    const cfg = this.nCfg;
    const dx = gx - kin.x, dy = gy - kin.y;
    const dxB = kin.cy * dx + kin.sy * dy;
    const dyB = -kin.sy * dx + kin.cy * dy;
    const dist = Math.sqrt(dxB * dxB + dyB * dyB + 1e-8);
    const gs = cfg.goal_scale;
    const si = this.navStateIn;
    const isDetV2 = cfg.actor_type === 'det_tanh_v2';

    if (isDetV2) {
      const sx = cfg.pos_scale_x || 2.10, sy = cfg.pos_scale_y || 1.30;
      si[0] = kin.x / sx;
      si[1] = kin.y / sy;
      si[2] = kin.cy;
      si[3] = kin.sy;
      si[4] = kin.linBx / 0.25;
      si[5] = kin.linBy / 0.25;
      si[6] = kin.angZ / 1.5;
      si[7] = kin.upright;
      si[8] = kin.trunkH / 0.12;
      si[9] = gx / sx;
      si[10] = gy / sy;
      si[11] = Math.tanh(dxB / gs);
      si[12] = Math.tanh(dyB / gs);
      si[13] = Math.tanh(dist / gs);
      si[14] = dxB / (dist + 1e-4);
      si[15] = dyB / (dist + 1e-4);
    } else {
      si[0] = kin.linBx / 0.25;
      si[1] = kin.linBy / 0.25;
      si[2] = kin.angZ / 1.5;
      si[3] = kin.upright;
      si[4] = kin.trunkH / 0.12;
      si[5] = Math.tanh(dxB / gs);
      si[6] = Math.tanh(dyB / gs);
      si[7] = Math.tanh(dist / gs);
      si[8] = dxB / (dist + 1e-4);
      si[9] = dyB / (dist + 1e-4);
    }

    const vFeat = this.visionRunner.encode(stereoCHW);
    const sFeat = this.runner.run('nav_state_enc', si, this.navStateEmb);
    this.navJointIn.set(vFeat, 0);
    this.navJointIn.set(sFeat, vFeat.length);

    const raw = this.runner.run('nav_head', this.navJointIn, this.navRaw);
    const act = [0, 0];
    if (isDetV2) {
      act[0] = Math.tanh(raw[0]);
      act[1] = Math.tanh(raw[1]);
    } else {
      const eps = cfg.eps;
      for (let d = 0; d < 2; d++) {
        const u = clip(0.5 * (Math.tanh(raw[2 * d]) + 1), eps * 0.5, 1 - eps * 0.5);
        const floor = Math.min(cfg.max_unimodal_floor, 1 / Math.min(u, 1 - u));
        const conc = softplus(raw[2 * d + 1] + this.rawInitConc) + floor;
        const bound = Math.min(0.5, (1 + eps) / Math.max(2, conc));
        act[d] = -1 + 2 * clip(u, bound, 1 - bound);
      }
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
