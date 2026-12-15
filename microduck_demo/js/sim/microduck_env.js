import { MicroDuckSimBase } from '../shared/env_base.js';

export class MicroDuckEnv extends MicroDuckSimBase {
  constructor(M, meta, models, mode = 'maze') {
    super(M, meta, models[mode === 'maze' ? 'maze' : 'open_floor']);
    this.wallPositions = [];
  }

  setMazeWalls(walls) {
    this.wallPositions = walls.map(w => w.pos);
    this.applyWalls();
    if (this.sim.nmocap > 0) this.sim.forward();
  }

  applyWalls() {
    const s = this.sim.check();
    const n = s.nmocap;
    if (!n) return;

    const count = Math.min(this.wallPositions.length, n);
    for (let i = 0; i < count; i++) s.mocap_pos.set(this.wallPositions[i], 3 * i);
    for (let i = count; i < n; i++) {
      s.mocap_pos[3 * i] = 0;
      s.mocap_pos[3 * i + 1] = 0;
      s.mocap_pos[3 * i + 2] = -5;
    }
  }

  reset(x = 0, y = 0, yaw = 0) {
    return this.resetPose(x, y, yaw, () => this.applyWalls());
  }

  stepLow(action14) {
    if (!this.stepPhysics(action14)) {
      this.fell = true;
      return true;
    }
    return this.finishStep();
  }
}
