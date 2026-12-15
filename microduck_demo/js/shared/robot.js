import * as THREE from 'three';
import { fetchJSON, fetchBuffer } from './util.js';
import { TEAL, AMBER, GREEN } from './view.js';

export const flatMat = (color, opacity) => new THREE.MeshBasicMaterial({ color, transparent: true, opacity, side: THREE.DoubleSide, depthWrite: false });

// Shared meshopt articulated MicroDuck 3D model loader

let meshesPromise = null;

export function loadMicroDuckMeshes() {
  if (!meshesPromise) {
    meshesPromise = Promise.all([
      import('../../vendor/meshopt/meshopt_decoder.js'),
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

export class MicroDuckRobot {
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

export function makeWaypointPin(r) {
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

export function createWaypointOverlay(parent, maxPins, pinRadius) {
  const pins = Array.from({ length: maxPins }, () => {
    const p = makeWaypointPin(pinRadius);
    parent.add(p.group);
    return p;
  });

  const pathPos = new Float32Array((maxPins + 2) * 3);
  const pathGeo = new THREE.BufferGeometry();
  pathGeo.setAttribute('position', new THREE.BufferAttribute(pathPos, 3));
  pathGeo.setDrawRange(0, 0);
  const pathLine = new THREE.Line(
    pathGeo,
    new THREE.LineDashedMaterial({ color: TEAL, dashSize: 0.06, gapSize: 0.035, transparent: true, opacity: 0.85 }),
  );
  pathLine.frustumCulled = false;

  const hoverRing = new THREE.Mesh(new THREE.RingGeometry(pinRadius * 0.72, pinRadius * 0.92, 40), flatMat(TEAL, 0.55));
  hoverRing.position.z = 0.008;
  hoverRing.visible = false;

  parent.add(pathLine, hoverRing);
  return { pins, pathPos, pathLine, hoverRing, maxPins };
}

export function updateWaypointOverlay(overlay, waypoints, activeIdx, atGoal, timeSec, robotXY, { zPin = 0.006, zPath = 0.01 } = {}) {
  const { pins, pathPos, pathLine, maxPins } = overlay;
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

  const n = Math.min(waypoints.length, maxPins);
  for (let i = 0; i < maxPins; i++) {
    const p = pins[i];
    p.group.visible = i < n;
    if (i >= n) continue;
    p.group.position.set(waypoints[i][0], waypoints[i][1], zPin);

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
    pathPos.set([robotXY[0], robotXY[1], zPath], 3 * k++);
    for (let i = activeIdx; i < n; i++) pathPos.set([waypoints[i][0], waypoints[i][1], zPath], 3 * k++);
    pathLine.geometry.attributes.position.needsUpdate = true;
    pathLine.geometry.setDrawRange(0, k);
    pathLine.computeLineDistances();
    pathLine.visible = k >= 2;
    return { x: waypoints[activeIdx][0], y: waypoints[activeIdx][1] };
  }
  pathLine.visible = false;
  return null;
}
