import * as THREE from 'three';
import { View, TEAL, AMBER, CORAL } from './shared/view.js';
import { loadMicroDuckMeshes, MicroDuckRobot, createWaypointOverlay, updateWaypointOverlay, flatMat } from './shared/robot.js';
import { yawOf } from './shared/util.js';

const OPTIONS = {
  background: [0xe6ebe9, 0x1a1e1d],
  fog: [14, 38],
  fov: 42,
  near: 0.02,
  far: 80,
  minDistance: 0.28,
  maxDistance: 14.0,
  hemi: [0x9aa4a0, 1.65],
  sun: 2.0,
  shadow: { size: 2048, extent: 3.4, far: 18, bias: -0.0003 },
  trailZ: 0.004,
  // 43.2m / 80 repeats = 0.54m exact maze cell pitch
  floor: { size: 43.2, px: 256, step: 256, major: ['#cfd7d3', '#424a48'], minor: ['#dde3e0', '#383f3d'], anisotropy: 4, repeat: 80 },
};

const TURN_SEGMENTS = 48;
const MAX_PINS = 48;

export class MicroDuckView extends View {
  static async create(stage, meta) {
    return new MicroDuckView(stage, await loadMicroDuckMeshes(), meta);
  }

  constructor(stage, assets, meta) {
    super(stage, OPTIONS);
    this.meta = meta;
    this.follow = false;
    this.goalXY = null;
    this.mazeMode = true;
    this.mazeCenter = [1.08, 1.08];

    this.robot = new MicroDuckRobot(this.scene, assets);
    this.initMaze();
    this.initMarkers();
  }

  initMaze() {
    const { cell_size: cs, wall_height: wh } = this.meta.maze;
    this.mazeGroup = new THREE.Group();
    this.wallBoxGeo = new THREE.BoxGeometry(1, 1, 1);
    this.wallEdgeGeo = new THREE.EdgesGeometry(this.wallBoxGeo);
    this.outerWallMat = new THREE.MeshStandardMaterial({ color: 0xc99668, roughness: 0.78, metalness: 0.04 });
    this.innerWallMat = new THREE.MeshStandardMaterial({ color: 0xc86448, roughness: 0.75, metalness: 0.05 });
    this.wallEdgeMat = new THREE.LineBasicMaterial({ color: 0x6b4a33, transparent: true, opacity: 0.35 });

    this.wallGhostMat = new THREE.MeshBasicMaterial({ color: TEAL, transparent: true, opacity: 0.36, depthWrite: false });
    this.wallGhost = new THREE.Mesh(this.wallBoxGeo, this.wallGhostMat);
    this.wallGhost.scale.set(cs, cs, wh);
    this.wallGhost.add(new THREE.LineSegments(this.wallEdgeGeo, new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.7 })));
    this.wallGhost.visible = false;

    this.scene.add(this.mazeGroup, this.wallGhost);
  }

  initMarkers() {
    this.wpOverlay = createWaypointOverlay(this.overlayGroup, MAX_PINS, this.meta.maze.goal_radius);

    this.shaft = new THREE.Mesh(new THREE.PlaneGeometry(1, 0.022), flatMat(TEAL, 0.88));
    this.tip = new THREE.Mesh(new THREE.CircleGeometry(0.044, 3), flatMat(TEAL, 0.88));
    this.turn = new THREE.Mesh(new THREE.RingGeometry(0.18, 0.20, TURN_SEGMENTS, 1, 0, 2 * Math.PI), flatMat(TEAL, 0.78));
    this.arrow = new THREE.Group();
    this.arrow.add(this.shaft, this.tip, this.turn);
    this.arrow.visible = false;
    this.overlayGroup.add(this.arrow);
  }

  setMaze(maze) {
    this.mazeGroup.clear();
    for (const w of maze.wallList) {
      const m = new THREE.Mesh(this.wallBoxGeo, w.inner ? this.innerWallMat : this.outerWallMat);
      m.scale.set(2 * w.size[0], 2 * w.size[1], 2 * w.size[2]);
      m.position.set(...w.pos);
      m.castShadow = m.receiveShadow = true;
      m.add(new THREE.LineSegments(this.wallEdgeGeo, this.wallEdgeMat));
      this.mazeGroup.add(m);
    }

    this.mazeCenter = maze.center();
    const ext = Math.max(2.4, Math.max(maze.rows, maze.cols) * maze.cellSize * 0.65);
    Object.assign(this.sun.shadow.camera, { left: -ext, right: ext, top: ext, bottom: -ext, far: ext * 5 + 8 });
    this.sun.shadow.camera.updateProjectionMatrix();
  }

  setModeVisuals(mode) {
    this.mazeMode = mode === 'maze';
    this.mazeGroup.visible = this.mazeMode;
    this.arrow.visible = mode === 'velocity';
    this.wallGhost.visible = false;
    if (mode === 'velocity') {
      this.setWaypoints([], 0, false, 0, null);
      this.setHover(null);
    }
  }

  setHover(pt, valid = true) {
    this.wallGhost.visible = false;
    this.wpOverlay.hoverRing.visible = !!pt;
    if (!pt) return;
    this.wpOverlay.hoverRing.position.set(pt.x, pt.y, 0.008);
    this.wpOverlay.hoverRing.material.color.setHex(valid ? TEAL : CORAL);
  }

  setWallHover(center, isWall, allowed) {
    this.wpOverlay.hoverRing.visible = false;
    this.wallGhost.visible = !!center;
    if (!center) return;
    this.wallGhost.position.set(center[0], center[1], 0.5 * this.meta.maze.wall_height + 0.002);
    this.wallGhostMat.color.setHex(!allowed ? CORAL : isWall ? AMBER : TEAL);
    this.wallGhostMat.opacity = !allowed ? 0.30 : isWall ? 0.42 : 0.36;
  }

  setWaypoints(waypoints, activeIdx, atGoal, timeSec, robotXY) {
    this.goalXY = updateWaypointOverlay(this.wpOverlay, waypoints, activeIdx, atGoal, timeSec, robotXY);
  }

  setCommand(q, vx = 0, w = 0) {
    this.arrow.visible = !!q;
    if (!q) return;
    this.arrow.position.set(q[0], q[1], 0.007);
    this.arrow.rotation.z = yawOf(q);

    const nVx = Math.max(0, vx / this.meta.vx_max);
    const len = 0.28 * nVx;
    this.shaft.visible = this.tip.visible = nVx > 0.04;
    this.shaft.scale.x = Math.max(len, 1e-3);
    this.shaft.position.set(0.13 + len * 0.5, 0, 0);
    this.tip.position.set(0.13 + len + 0.025, 0, 0);

    const segs = Math.min(TURN_SEGMENTS, Math.round(Math.min(1, Math.abs(w) / this.meta.w_max) * 0.42 * TURN_SEGMENTS));
    this.turn.visible = segs > 0;
    this.turn.geometry.setDrawRange(0, 6 * segs);
    this.turn.scale.y = w >= 0 ? 1 : -1;
  }

  // camera presets

  overviewMaze(maze) {
    this.follow = false;
    const [cx, cy] = maze.center();
    const d = Math.max(maze.rows, maze.cols) * maze.cellSize * 1.12 + 0.50;
    this.controls.target.set(cx, cy, 0.06);
    this.camera.position.set(cx + d * 0.48, cy - d * 0.52, d * 0.84);
    this.controls.update();
  }

  overviewOpen(q, goal) {
    this.follow = false;
    const [gx, gy] = goal || [q[0], q[1]];
    const cx = 0.5 * (q[0] + gx), cy = 0.5 * (q[1] + gy);
    const d = Math.min(4.2, Math.max(1.5, Math.hypot(gx - q[0], gy - q[1]) * 1.15 + 1.35));
    this.controls.target.set(cx, cy, 0.06);
    this.camera.position.set(cx + d * 0.52, cy - d * 0.65, d * 0.72);
    this.controls.update();
  }

  chase(q, goal = null) {
    this.follow = true;
    const yaw = yawOf(q);
    let ux = Math.cos(yaw), uy = Math.sin(yaw);
    if (goal) {
      const dx = goal[0] - q[0], dy = goal[1] - q[1], d = Math.hypot(dx, dy);
      if (d > 0.15) { ux = dx / d; uy = dy / d; }
    }
    const dist = this.mazeMode ? 1.20 : 1.05;
    const el = 36 * Math.PI / 180;
    this.controls.target.set(q[0], q[1], 0.10);
    this.camera.position.set(
      q[0] - dist * Math.cos(el) * ux + dist * 0.35 * uy,
      q[1] - dist * Math.cos(el) * uy - dist * 0.35 * ux,
      0.10 + dist * Math.sin(el),
    );
    this.controls.update();
  }

  setRobot(q) {
    this.robot.set(q);
    if (this.follow) {
      const t = this.controls.target, g = this.goalXY;
      const tx = g ? q[0] + 0.28 * (g.x - q[0]) : q[0];
      const ty = g ? q[1] + 0.28 * (g.y - q[1]) : q[1];
      this.moveCamera((tx - t.x) * 0.08, (ty - t.y) * 0.08);
    }

    const [fx, fy] = this.mazeMode ? this.mazeCenter : [q[0], q[1]];
    const [sx, sy, sz] = this.mazeMode ? [2.4, -3.0, 5.2] : [1.6, -2.1, 3.6];
    this.sun.position.set(fx + sx, fy + sy, sz);
    this.sun.target.position.set(fx, fy, 0);
    const step = this.meta.maze.cell_size;
    this.floor.position.set(Math.round(fx / step) * step, Math.round(fy / step) * step, 0);
  }
}
