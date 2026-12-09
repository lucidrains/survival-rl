import * as THREE from 'three';
import { View, TEAL, AMBER, GREEN, CORAL } from './view.js';
import { fetchJSON, fetchBuffer } from './util.js';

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
const yawOf = (q) => Math.atan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] * q[5] + q[6] * q[6]));
const flatMat = (color, opacity) => new THREE.MeshBasicMaterial({ color, transparent: true, opacity, side: THREE.DoubleSide, depthWrite: false });

// meshopt visual loader

let meshesPromise = null;

function loadMeshes() {
  if (!meshesPromise) {
    meshesPromise = Promise.all([
      import('../vendor/meshopt/meshopt_decoder.js'),
      fetchJSON('assets/microduck/model.json'),
      fetchBuffer('assets/microduck/meshes.bin.gz'),
    ]).then(async ([{ MeshoptDecoder }, model, buf]) => {
      await MeshoptDecoder.ready;
      const src = new Uint8Array(buf);
      const part = (p) => src.subarray(p.offset, p.offset + p.bytes);

      return {
        model,
        meshes: model.meshes.map(m => {
          const pos = new Uint8Array(m.nv * 8);
          const nrm = new Uint8Array(m.nv * 4);
          const idx = new Uint8Array(m.nf * 12);
          MeshoptDecoder.decodeVertexBuffer(pos, m.nv, 8, part(m.pos));
          MeshoptDecoder.decodeVertexBuffer(nrm, m.nv, 4, part(m.nrm), 'OCTAHEDRAL');
          MeshoptDecoder.decodeIndexBuffer(idx, 3 * m.nf, 4, part(m.idx));

          const g = new THREE.BufferGeometry();
          g.setAttribute('position', new THREE.InterleavedBufferAttribute(new THREE.InterleavedBuffer(new Uint16Array(pos.buffer), 4), 3, 0, false));
          g.setAttribute('normal', new THREE.InterleavedBufferAttribute(new THREE.InterleavedBuffer(new Int8Array(nrm.buffer), 4), 3, 0, true));
          g.setIndex(new THREE.BufferAttribute(new Uint32Array(idx.buffer), 1));
          g.computeBoundingSphere();
          return { geometry: g, lo: m.lo, scale: m.scale };
        }),
      };
    });
    meshesPromise.catch(() => { meshesPromise = null; });
  }
  return meshesPromise;
}

// articulated microduck mesh

class MicroDuckRobot {
  constructor(scene, { model, meshes }) {
    this.model = model;
    const mats = new Map();
    const materialOf = (rgba) => {
      const k = rgba.join(',');
      if (!mats.has(k)) {
        const c = new THREE.Color(rgba[0], rgba[1], rgba[2]);
        const dark = 0.299 * c.r + 0.587 * c.g + 0.114 * c.b < 0.22;
        const orange = c.r > 0.85 && c.g < 0.75;
        mats.set(k, new THREE.MeshStandardMaterial({
          color: dark ? new THREE.Color(0x232629) : c,
          roughness: orange ? 0.36 : dark ? 0.55 : 0.42,
          metalness: dark ? 0.15 : orange ? 0.05 : 0.18,
        }));
      }
      return mats.get(k);
    };

    this.root = new THREE.Group();
    scene.add(this.root);
    this.bodies = model.bodies.map(() => new THREE.Group());
    model.bodies.forEach((b, i) => (b.parent < 0 ? this.root : this.bodies[b.parent]).add(this.bodies[i]));

    for (const g of model.geoms) {
      const m = meshes[g.mesh];
      const frame = new THREE.Group();
      const mesh = new THREE.Mesh(m.geometry, materialOf(g.rgba));
      frame.position.set(...g.pos);
      frame.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
      mesh.position.set(...m.lo);
      mesh.scale.set(...m.scale);
      mesh.castShadow = mesh.receiveShadow = true;
      frame.add(mesh);
      this.bodies[g.body].add(frame);
    }

    this.axis = model.bodies.map(b => b.joint ? new THREE.Vector3(...b.joint.axis) : null);
    this.base = model.bodies.map(b => new THREE.Quaternion(b.quat[1], b.quat[2], b.quat[3], b.quat[0]));
    this.turn = new THREE.Quaternion();
  }

  set(q) {
    this.model.bodies.forEach((b, i) => {
      const node = this.bodies[i];
      if (b.parent < 0) {
        node.position.set(q[0], q[1], q[2]);
        node.quaternion.set(q[4], q[5], q[6], q[3]).normalize();
      } else {
        node.position.set(...b.pos);
        node.quaternion.copy(this.base[i]);
        if (b.joint?.type === 3) node.quaternion.multiply(this.turn.setFromAxisAngle(this.axis[i], q[b.joint.qadr]));
      }
    });
  }
}

function makePin(r) {
  const group = new THREE.Group();
  const ring = new THREE.Mesh(new THREE.RingGeometry(r * 0.78, r, 48), flatMat(TEAL, 0.85));
  const disc = new THREE.Mesh(new THREE.CircleGeometry(r * 0.78, 48), flatMat(TEAL, 0.16));
  const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.005, 0.005, 0.18, 10), new THREE.MeshStandardMaterial({ color: TEAL, roughness: 0.4 }));
  stem.rotation.x = Math.PI / 2;
  stem.position.z = 0.09;

  const head = new THREE.Mesh(
    new THREE.SphereGeometry(0.022, 18, 14),
    new THREE.MeshStandardMaterial({ color: TEAL, emissive: TEAL, emissiveIntensity: 0.35, roughness: 0.3 }),
  );
  head.position.z = 0.19;
  head.castShadow = true;

  group.add(ring, disc, stem, head);
  group.visible = false;
  return { group, ring, disc, stem, head };
}

// 3d viewport

export class MicroDuckView extends View {
  static async create(stage, meta) {
    return new MicroDuckView(stage, await loadMeshes(), meta);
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
    const r = this.meta.maze.goal_radius;
    this.pins = Array.from({ length: MAX_PINS }, () => {
      const p = makePin(r);
      this.scene.add(p.group);
      return p;
    });

    this.pathPos = new Float32Array((MAX_PINS + 2) * 3);
    const pathGeo = new THREE.BufferGeometry();
    pathGeo.setAttribute('position', new THREE.BufferAttribute(this.pathPos, 3));
    pathGeo.setDrawRange(0, 0);
    this.pathLine = new THREE.Line(
      pathGeo,
      new THREE.LineDashedMaterial({ color: TEAL, dashSize: 0.06, gapSize: 0.035, transparent: true, opacity: 0.85 }),
    );
    this.pathLine.frustumCulled = false;

    this.hoverRing = new THREE.Mesh(new THREE.RingGeometry(r * 0.72, r * 0.92, 40), flatMat(TEAL, 0.55));
    this.hoverRing.position.z = 0.008;
    this.hoverRing.visible = false;

    this.shaft = new THREE.Mesh(new THREE.PlaneGeometry(1, 0.022), flatMat(TEAL, 0.88));
    this.tip = new THREE.Mesh(new THREE.CircleGeometry(0.044, 3), flatMat(TEAL, 0.88));
    this.turn = new THREE.Mesh(new THREE.RingGeometry(0.18, 0.20, TURN_SEGMENTS, 1, 0, 2 * Math.PI), flatMat(TEAL, 0.78));
    this.arrow = new THREE.Group();
    this.arrow.add(this.shaft, this.tip, this.turn);
    this.arrow.visible = false;

    this.scene.add(this.pathLine, this.hoverRing, this.arrow);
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
    this.hoverRing.visible = !!pt;
    if (!pt) return;
    this.hoverRing.position.set(pt.x, pt.y, 0.008);
    this.hoverRing.material.color.setHex(valid ? TEAL : CORAL);
  }

  setWallHover(center, isWall, allowed) {
    this.hoverRing.visible = false;
    this.wallGhost.visible = !!center;
    if (!center) return;
    this.wallGhost.position.set(center[0], center[1], 0.5 * this.meta.maze.wall_height + 0.002);
    this.wallGhostMat.color.setHex(!allowed ? CORAL : isWall ? AMBER : TEAL);
    this.wallGhostMat.opacity = !allowed ? 0.30 : isWall ? 0.42 : 0.36;
  }

  setWaypoints(waypoints, activeIdx, atGoal, timeSec, robotXY) {
    const style = (p, color, ringOp, discOp, scale, pin, headZ = 0.19) => {
      p.ring.material.color.setHex(color); p.ring.material.opacity = ringOp;
      p.disc.material.color.setHex(color); p.disc.material.opacity = discOp;
      p.ring.scale.setScalar(scale); p.disc.scale.setScalar(scale);
      p.stem.visible = p.head.visible = pin;
      if (!pin) return;
      p.stem.material.color.setHex(color);
      p.head.material.color.setHex(color);
      p.head.material.emissive.setHex(color);
      p.head.position.z = headZ;
    };

    const n = Math.min(waypoints.length, MAX_PINS);
    for (let i = 0; i < MAX_PINS; i++) {
      const p = this.pins[i];
      p.group.visible = i < n;
      if (i >= n) continue;
      p.group.position.set(waypoints[i][0], waypoints[i][1], 0.006);

      const isFinal = i === n - 1;
      if (i < activeIdx) {
        style(p, GREEN, 0.50, 0.12, 0.58, false);
      } else if (i === activeIdx) {
        const done = isFinal && atGoal;
        const pulse = 1 + (done ? 0.05 * Math.sin(timeSec * 6) : 0.03 * Math.sin(timeSec * 3.5));
        style(p, done ? GREEN : TEAL, 0.92, done ? 0.28 + 0.07 * Math.sin(timeSec * 6) : 0.16, pulse, true, 0.19 + 0.012 * Math.sin(timeSec * 4));
      } else {
        style(p, AMBER, isFinal ? 0.85 : 0.55, isFinal ? 0.15 : 0.08, isFinal ? 0.85 : 0.55, isFinal || n <= 8, isFinal ? 0.19 : 0.13);
      }
    }

    if (n > 0 && activeIdx < n && robotXY) {
      let k = 0;
      this.pathPos.set([robotXY[0], robotXY[1], 0.01], 3 * k++);
      for (let i = activeIdx; i < n; i++) this.pathPos.set([waypoints[i][0], waypoints[i][1], 0.01], 3 * k++);
      this.pathLine.geometry.attributes.position.needsUpdate = true;
      this.pathLine.geometry.setDrawRange(0, k);
      this.pathLine.computeLineDistances();
      this.pathLine.visible = k >= 2;
      this.goalXY = { x: waypoints[activeIdx][0], y: waypoints[activeIdx][1] };
    } else {
      this.pathLine.visible = false;
      this.goalXY = null;
    }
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
