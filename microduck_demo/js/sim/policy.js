// Pure-JS inference for U-Maze NavActor on top of shared SuperMimic WalkerRuntime

import { clip } from '../shared/util.js';
import { parseBinaryBundle, WalkerRuntime, softplus, invSoftplus } from '../shared/net.js';

export class MicroDuckPolicies extends WalkerRuntime {
  constructor(buffer) {
    const b = parseBinaryBundle(buffer, 'SRLP');
    super(b);
    this.nCfg = b.header.nav;
    this.hasNav = !!b.nets.nav_actor;
    this.navFeat = new Float32Array(14);
    this.navRaw = new Float32Array(4);
    this.rawInitConc = this.nCfg ? invSoftplus(this.nCfg.init_conc) : 0;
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
