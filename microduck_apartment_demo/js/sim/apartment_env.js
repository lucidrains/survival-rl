import { MicroDuckSimBase } from '../shared/env_base.js';
import { clip } from '../shared/util.js';

// MuJoCo 3.7 WASM bipedal MicroDuck simulator + exact 2D apartment obstacle & dynamic clutter physics

export class MicroDuckApartmentSim extends MicroDuckSimBase {
  constructor(M, meta, openFloorMjb) {
    super(M, meta, openFloorMjb);
    this.apartment = null;
    this.extraObstacles = [];
    this.dynClutter = [];
    this.hitObs = false;
  }

  setApartment(apt) {
    this.apartment = apt;
    this.extraObstacles = [];
    const byType = (lbl) => apt.obstacles_2d.filter(o => o.kind === 'clutter' && o.label === lbl);
    const ordered = [...byType('clutter_box'), ...byType('clutter_cyl'), ...byType('clutter_ball')];
    this.dynClutter = ordered.map(o => ({
      obs: o, vx: 0, vy: 0, wz: 0,
      isBall: o.label.includes('ball'),
      rad: o.shape === 'circle' ? o.sx : Math.hypot(o.sx, o.sy),
      mesh: null,
    }));
  }

  bindClutterMeshes(meshes) {
    for (let i = 0; i < Math.min(this.dynClutter.length, meshes.length); i++) this.dynClutter[i].mesh = meshes[i];
  }

  addDroppedObstacle(obs2d, mesh = null) {
    this.extraObstacles.push(obs2d);
    this.dynClutter.push({
      obs: obs2d, vx: 0, vy: 0, wz: 0,
      isBall: obs2d.label.includes('ball'),
      rad: obs2d.shape === 'circle' ? obs2d.sx : Math.hypot(obs2d.sx, obs2d.sy),
      mesh,
    });
  }

  pointClearanceStatic(x, y) {
    const apt = this.apartment;
    if (!apt) return { dist: 10, nx: 0, ny: 0 };
    return this._clearanceOver(x, y, apt.obstacles_2d.filter(o => o.kind !== 'clutter'));
  }

  _clearanceOver(x, y, list) {
    let minD = 10, nx = 0, ny = 0;
    for (const o of list) {
      if (o.shape === 'circle') {
        const rx = x - o.cx, ry = y - o.cy, len = Math.hypot(rx, ry), d = len - o.sx;
        if (d < minD) { minD = d; nx = len > 1e-6 ? rx / len : 1; ny = len > 1e-6 ? ry / len : 0; }
      } else {
        const c = Math.cos(o.yaw), s = Math.sin(o.yaw), rx = x - o.cx, ry = y - o.cy;
        const lx = rx * c + ry * s, ly = -rx * s + ry * c, qx = Math.abs(lx) - o.sx, qy = Math.abs(ly) - o.sy;
        let d, lnx, lny;
        if (qx > 0 || qy > 0) {
          const ox = Math.max(qx, 0), oy = Math.max(qy, 0); d = Math.hypot(ox, oy);
          lnx = d > 1e-6 ? (lx >= 0 ? ox : -ox) / d : 1; lny = d > 1e-6 ? (ly >= 0 ? oy : -oy) / d : 0;
        } else if (qx > qy) { d = qx; lnx = lx >= 0 ? 1 : -1; lny = 0; }
        else { d = qy; lnx = 0; lny = ly >= 0 ? 1 : -1; }
        if (d < minD) { minD = d; nx = lnx * c - lny * s; ny = lnx * s + lny * c; }
      }
    }
    return { dist: minD, nx, ny };
  }

  allObstacles() {
    if (!this.apartment) return this.extraObstacles;
    return this.extraObstacles.length ? this.apartment.obstacles_2d.concat(this.extraObstacles) : this.apartment.obstacles_2d;
  }

  inFootprint(x, y, pad = 0.04) {
    const apt = this.apartment;
    if (!apt) return false;
    for (const rm of Object.values(apt.rooms)) {
      if (x >= rm.x0 - pad && x <= rm.x1 + pad && y >= rm.y0 - pad && y <= rm.y1 + pad) return true;
    }
    return false;
  }

  roomOfPoint(x, y) {
    const apt = this.apartment;
    if (!apt) return null;
    for (const [k, rm] of Object.entries(apt.rooms)) {
      if (x >= rm.x0 - 0.05 && x <= rm.x1 + 0.05 && y >= rm.y0 - 0.05 && y <= rm.y1 + 0.05) return k;
    }
    return null;
  }

  pointClearance(x, y) {
    if (!this.apartment) return { dist: 10, nx: 0, ny: 0 };
    return this._clearanceOver(x, y, this.allObstacles());
  }

  isFreePoint(x, y, margin = 0.02) {
    if (!this.inFootprint(x, y, 0.03)) return false;
    const r = (this.apartment?.robot_radius ?? 0.088) + margin;
    return this.pointClearance(x, y).dist >= r;
  }

  sampleFreeInRoom(roomName) {
    const rm = this.apartment?.rooms?.[roomName];
    if (!rm) return [0, 0];
    for (let t = 0; t < 80; t++) {
      const x = rm.x0 + 0.12 + Math.random() * Math.max(0.05, rm.x1 - rm.x0 - 0.24);
      const y = rm.y0 + 0.12 + Math.random() * Math.max(0.05, rm.y1 - rm.y0 - 0.24);
      if (this.isFreePoint(x, y, 0.04)) return [x, y];
    }
    return this.snapToFree(rm.center[0], rm.center[1]);
  }

  snapToFree(x, y) {
    const apt = this.apartment;
    if (!apt) return [x, y];
    const bx = 0.5 * apt.apt_w - 0.14, by = 0.5 * apt.apt_h - 0.14;
    let cx = clip(x, -bx, bx), cy = clip(y, -by, by);
    const target = apt.robot_radius + 0.03;
    for (let it = 0; it < 12; it++) {
      const c = this.pointClearance(cx, cy);
      if (c.dist >= target) break;
      const push = target - c.dist + 0.01;
      cx = clip(cx + c.nx * push, -bx, bx);
      cy = clip(cy + c.ny * push, -by, by);
    }
    return [cx, cy];
  }

  // Coarse architectural room-doorway routing (used only when autoRouteRooms is enabled)
  roomRoute(fromXY, toXY) {
    const apt = this.apartment;
    if (!apt) return [toXY];
    const roomOf = ([x, y]) => {
      for (const [k, rm] of Object.entries(apt.rooms)) {
        if (x >= rm.x0 - 0.05 && x <= rm.x1 + 0.05 && y >= rm.y0 - 0.05 && y <= rm.y1 + 0.05) return k;
      }
      let best = 'living', bestD = Infinity;
      for (const [k, rm] of Object.entries(apt.rooms)) {
        const d = Math.hypot(x - rm.center[0], y - rm.center[1]);
        if (d < bestD) { bestD = d; best = k; }
      }
      return best;
    };

    const rStart = roomOf(fromXY), rEnd = roomOf(toXY);
    if (rStart === rEnd) return [toXY];

    const adj = {};
    for (const k of Object.keys(apt.rooms)) adj[k] = [];
    for (const dp of apt.doorways) {
      const near = Object.entries(apt.rooms).filter(([, rm]) =>
        dp[0] >= rm.x0 - 0.14 && dp[0] <= rm.x1 + 0.14 && dp[1] >= rm.y0 - 0.14 && dp[1] <= rm.y1 + 0.14
      ).map(([k]) => k);
      for (let i = 0; i < near.length; i++) {
        for (let j = i + 1; j < near.length; j++) {
          adj[near[i]].push({ to: near[j], door: dp });
          adj[near[j]].push({ to: near[i], door: dp });
        }
      }
    }

    const q = [rStart];
    const prev = new Map([[rStart, null]]);
    while (q.length) {
      const cur = q.shift();
      if (cur === rEnd) break;
      for (const edge of adj[cur] || []) {
        if (!prev.has(edge.to)) {
          prev.set(edge.to, { from: cur, door: edge.door });
          q.push(edge.to);
        }
      }
    }
    if (!prev.has(rEnd)) return [toXY];

    const doors = [];
    for (let cur = rEnd; prev.get(cur); cur = prev.get(cur).from) doors.push(prev.get(cur).door);
    doors.reverse();
    return [...doors.map(d => this.snapToFree(d[0], d[1])), toXY];
  }

  reset(x = 0, y = 0, yaw = 0) {
    this.hitObs = false;
    return this.resetPose(x, y, yaw);
  }

  stepLow(action14) {
    if (!this.stepPhysics(action14)) {
      this.fell = true;
      return true;
    }

    const s = this.sim;
    this.hitObs = false;
    if (this.apartment) {
      const r = this.apartment.robot_radius;
      const dt = this.meta.control_dt;
      const rx = s.qpos[0], ry = s.qpos[1];

      // 1. Dynamic clutter impulse response (balls roll, boxes/baskets slide & spin)
      for (const dc of this.dynClutter) {
        const o = dc.obs;
        const c = this._clearanceOver(rx, ry, [o]);
        if (c.dist < r) {
          this.hitObs = true;
          const pen = r - c.dist;
          const push = Math.max(0.28, Math.hypot(s.qvel[0], s.qvel[1]) * 2.4) * (dc.isBall ? 1.55 : 0.95);
          dc.vx += -c.nx * push;
          dc.vy += -c.ny * push;
          dc.wz += ((rx - o.cx) * (-c.ny) - (ry - o.cy) * (-c.nx)) * 18.0;
          o.cx -= c.nx * pen * 0.75;
          o.cy -= c.ny * pen * 0.75;
          s.qpos[0] += c.nx * pen * 0.25;
          s.qpos[1] += c.ny * pen * 0.25;
        }
        if (Math.hypot(dc.vx, dc.vy) > 1e-4 || Math.abs(dc.wz) > 1e-4) {
          o.cx += dc.vx * dt;
          o.cy += dc.vy * dt;
          o.yaw += dc.wz * dt;
          const wallC = this.pointClearanceStatic(o.cx, o.cy);
          if (wallC.dist < dc.rad * 0.75) {
            const p2 = dc.rad * 0.75 - wallC.dist;
            o.cx += wallC.nx * p2;
            o.cy += wallC.ny * p2;
            const vn = dc.vx * wallC.nx + dc.vy * wallC.ny;
            if (vn < 0) { dc.vx -= 1.45 * vn * wallC.nx; dc.vy -= 1.45 * vn * wallC.ny; }
          }
          const damp = dc.isBall ? 0.96 : 0.86;
          dc.vx *= damp; dc.vy *= damp; dc.wz *= 0.85;
          if (dc.mesh) {
            dc.mesh.position.x = o.cx;
            dc.mesh.position.y = o.cy;
            dc.mesh.rotation.z = o.yaw;
          }
        }
      }

      // 2. Static walls & furniture solid contact resolution
      for (let it = 0; it < 3; it++) {
        const c = this.pointClearanceStatic(s.qpos[0], s.qpos[1]);
        if (c.dist < r) {
          this.hitObs = true;
          const pen = r - c.dist;
          s.qpos[0] += c.nx * pen;
          s.qpos[1] += c.ny * pen;
        } else {
          break;
        }
      }
      if (this.hitObs) s.forward();
    }

    return this.finishStep();
  }
}
