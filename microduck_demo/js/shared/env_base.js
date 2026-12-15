import { MjSim } from './mujoco.js';
import { clip } from './util.js';

// Shared 50 Hz MuJoCo WASM MicroDuck base simulator (34D proprio + 9D navState + fall detection)

export class MicroDuckSimBase {
  constructor(M, meta, mjb) {
    this.meta = meta;
    this.sim = new MjSim(M, mjb);
    this.sim.timestep[0] = meta.timestep;

    this.proprio = new Float32Array(34);
    this.navState = new Float32Array(9);
    this.kin = { x: 0, y: 0, z: 0.12, yaw: 0, cy: 1, sy: 0, upright: 1, trunkH: 0.12, linBx: 0, linBy: 0, angZ: 0 };
    this.stepCount = 0;
    this.fell = false;
  }

  resetPose(x = 0, y = 0, yaw = 0, beforeForward = null) {
    const s = this.sim, m = this.meta;
    s.reset();
    if (beforeForward) beforeForward();
    s.qpos.set(m.home_qpos);
    s.qpos[0] = x;
    s.qpos[1] = y;
    s.qpos[3] = Math.cos(0.5 * yaw);
    s.qpos[4] = 0;
    s.qpos[5] = 0;
    s.qpos[6] = Math.sin(0.5 * yaw);
    s.qvel.fill(0);
    s.ctrl.set(m.home_ctrl);
    s.forward();

    this.stepCount = 0;
    this.fell = false;
    return this.updateKinematics();
  }

  updateKinematics() {
    const s = this.sim, m = this.meta;
    const q = s.qpos, v = s.qvel, X = s.site_xmat;
    const i9 = 9 * m.trunk_origin_site;

    // projected gravity: -R_trunk^T @ [0, 0, 1]
    const gx = -X[i9 + 6], gy = -X[i9 + 7], gz = -X[i9 + 8];
    const ax = s.sensordata[m.ang_adr], ay = s.sensordata[m.ang_adr + 1], az = s.sensordata[m.ang_adr + 2];
    const lwx = s.sensordata[m.lin_adr], lwy = s.sensordata[m.lin_adr + 1];

    const qw = q[3], qx = q[4], qy = q[5], qz = q[6];
    const yaw = Math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz));
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const linBx = cy * lwx + sy * lwy;
    const linBy = -sy * lwx + cy * lwy;
    const upright = -gz;
    const trunkH = s.xpos[3 * m.trunk_body + 2];

    // 34d proprio: g(3), ang_local(3), joint_pos_delta(14), joint_vel(14)
    const p = this.proprio, home = m.home_qpos;
    p[0] = gx; p[1] = gy; p[2] = gz;
    p[3] = ax; p[4] = ay; p[5] = az;
    for (let j = 0; j < 14; j++) p[6 + j] = q[7 + j] - home[7 + j];
    for (let j = 0; j < 14; j++) p[20 + j] = v[6 + j];

    // 9d nav state: x, y, cy, sy, lin_bx, lin_by, ang_z, upright, trunk_h
    const n = this.navState;
    n[0] = q[0]; n[1] = q[1]; n[2] = cy; n[3] = sy;
    n[4] = linBx; n[5] = linBy; n[6] = az; n[7] = upright; n[8] = trunkH;

    return Object.assign(this.kin, { x: q[0], y: q[1], z: trunkH, yaw, cy, sy, upright, trunkH, linBx, linBy, angZ: az });
  }

  stepPhysics(action14) {
    const s = this.sim, m = this.meta;
    for (let j = 0; j < 14; j++) {
      s.ctrl[j] = m.home_ctrl[j] + m.action_scale * clip(action14[j], -1, 1);
    }

    const bad = s.step(m.substeps);
    let finite = bad === 0;
    for (let i = 0; i < s.qpos.length; i++) if (!Number.isFinite(s.qpos[i])) finite = false;
    for (let i = 0; i < s.qvel.length; i++) if (!Number.isFinite(s.qvel[i])) finite = false;
    this.stepCount++;
    return finite;
  }

  finishStep() {
    const k = this.updateKinematics();
    this.fell = k.upright < 0.55 || k.trunkH < 0.065;
    return this.fell;
  }
}
