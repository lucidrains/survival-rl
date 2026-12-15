import * as THREE from 'three';
import { OrbitControls } from '../../vendor/three/OrbitControls.js';
import { isDark, onThemeChange } from './util.js';

export const TEAL = 0x11917e;
export const AMBER = 0xe5941a;
export const GREEN = 0x22c55e;
export const CORAL = 0xd65a31;

function floorTexture(dark, { px, step, major, minor, fill }) {
  const c = document.createElement('canvas');
  c.width = c.height = px;
  const x = c.getContext('2d');
  const line = (k, color, width) => {
    x.strokeStyle = color;
    x.lineWidth = width;
    x.beginPath(); x.moveTo(k, 0); x.lineTo(k, px); x.stroke();
    x.beginPath(); x.moveTo(0, k); x.lineTo(px, k); x.stroke();
  };

  x.fillStyle = fill ? fill[+dark] : (dark ? '#313736' : '#eef1ef');
  x.fillRect(0, 0, px, px);
  for (let k = 0; k <= px; k += step) line(k, major[+dark], 2);
  if (minor) for (let k = step / 2; k < px; k += step) line(k, minor[+dark], 1);

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export class View {
  constructor(stage, o) {
    this.stage = stage;
    this.o = o;

    const r = this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    r.setPixelRatio(Math.min(2, devicePixelRatio || 1));
    r.shadowMap.enabled = true;
    r.shadowMap.type = THREE.PCFShadowMap;
    r.outputColorSpace = THREE.SRGBColorSpace;
    r.toneMapping = THREE.ACESFilmicToneMapping;
    r.toneMappingExposure = o.exposure ?? 1.04;
    stage.prepend(r.domElement);

    const scene = this.scene = new THREE.Scene();
    scene.background = new THREE.Color();
    scene.fog = new THREE.Fog(0, ...o.fog);

    const cam = this.camera = new THREE.PerspectiveCamera(o.fov, 16 / 10, o.near, o.far);
    cam.up.set(0, 0, 1);

    const c = this.controls = new OrbitControls(cam, r.domElement);
    Object.assign(c, {
      enableDamping: true,
      dampingFactor: 0.09,
      maxPolarAngle: Math.PI * 0.47,
      minDistance: o.minDistance,
      maxDistance: o.maxDistance,
    });

    // studio 3-point lighting
    scene.add(new THREE.HemisphereLight(0xffffff, o.hemi[0], o.hemi[1]));
    const sun = this.sun = new THREE.DirectionalLight(o.sunColor ?? 0xfffaf2, o.sun);
    sun.castShadow = true;
    sun.shadow.mapSize.set(o.shadow.size, o.shadow.size);
    sun.shadow.bias = o.shadow.bias ?? -0.0004;
    sun.shadow.normalBias = 0.004;
    const e = o.shadow.extent;
    Object.assign(sun.shadow.camera, { left: -e, right: e, top: e, bottom: -e, near: 0.2, far: o.shadow.far });

    const rim = new THREE.DirectionalLight(0xdcebf7, o.rimIntensity ?? 0.45);
    rim.position.set(...(o.rimPos ?? [2.5, 3.0, 2.2]));
    scene.add(sun, sun.target, rim);

    // infinite grid floor & overlay group (trail lives inside overlayGroup so stereo cameras can hide overlays cleanly)
    this.floor = new THREE.Mesh(
      new THREE.PlaneGeometry(o.floor.size, o.floor.size),
      new THREE.MeshStandardMaterial({ roughness: 0.92, metalness: 0.02 }),
    );
    if (o.floor.z) this.floor.position.z = o.floor.z;
    this.floor.receiveShadow = true;

    this.overlayGroup = new THREE.Group();
    const trailCap = o.trailLen ?? 800;
    this.trail = { n: trailCap, count: 0, pos: new Float32Array(trailCap * 3) };
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(this.trail.pos, 3));
    geo.setDrawRange(0, 0);
    this.trailLine = new THREE.Line(geo, new THREE.LineBasicMaterial({ color: TEAL, transparent: true, opacity: o.trailOpacity ?? 0.65 }));
    this.trailLine.frustumCulled = false;
    this.overlayGroup.add(this.trailLine);
    scene.add(this.floor, this.overlayGroup);

    this.dark = null;
    this.setDark(isDark());
    onThemeChange(() => this.setDark(isDark()));

    new ResizeObserver(() => this.resize()).observe(stage);
    this.resize();
    this.visible = true;
    new IntersectionObserver(([entry]) => { this.visible = entry.isIntersecting; }).observe(stage);

    this.onPick = null;
    this.onHover = null;
    this.initPicking();
  }

  setDark(dark) {
    if (dark === this.dark) return;
    this.dark = dark;
    this.scene.background.set(this.o.background[+dark]);
    this.scene.fog.color.set(this.o.background[+dark]);

    const f = this.floor.material;
    f.map?.dispose();
    f.map = floorTexture(dark, this.o.floor);
    if (this.o.floor.anisotropy) f.map.anisotropy = this.o.floor.anisotropy;
    f.map.repeat.set(this.o.floor.repeat, this.o.floor.repeat);
    f.needsUpdate = true;
  }

  resize() {
    const w = this.stage.clientWidth, h = this.stage.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  clearTrail() {
    this.trail.count = 0;
    this.trailLine.geometry.setDrawRange(0, 0);
  }

  pushTrail(x, y) {
    const t = this.trail;
    if (t.count === t.n) { t.pos.copyWithin(0, 3); t.count--; }
    t.pos.set([x, y, this.o.trailZ], 3 * t.count++);
    this.trailLine.geometry.attributes.position.needsUpdate = true;
    this.trailLine.geometry.setDrawRange(0, t.count);
  }

  moveCamera(dx, dy, dz = 0) {
    this.controls.target.x += dx; this.controls.target.y += dy; this.controls.target.z += dz;
    this.camera.position.x += dx; this.camera.position.y += dy; this.camera.position.z += dz;
  }

  initPicking() {
    const canvas = this.renderer.domElement;
    const ray = new THREE.Raycaster();
    const ndc = new THREE.Vector2();
    const floor = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
    const hit = new THREE.Vector3();

    const intersect = (cx, cy) => {
      const r = canvas.getBoundingClientRect();
      ndc.set(((cx - r.left) / r.width) * 2 - 1, -((cy - r.top) / r.height) * 2 + 1);
      ray.setFromCamera(ndc, this.camera);
      return ray.ray.intersectPlane(floor, hit) ? hit : null;
    };

    let down = null;
    canvas.addEventListener('pointerdown', (e) => {
      if (e.button === 0) down = { x: e.clientX, y: e.clientY, id: e.pointerId, t: performance.now(), shift: e.shiftKey };
    });
    canvas.addEventListener('pointercancel', () => { down = null; });
    canvas.addEventListener('pointerleave', () => { this.onHover?.(null); });
    canvas.addEventListener('pointermove', (e) => {
      if (!this.onHover || down) {
        if (down && Math.hypot(e.clientX - down.x, e.clientY - down.y) > 6) this.onHover?.(null);
        return;
      }
      const p = intersect(e.clientX, e.clientY);
      this.onHover(p ? { x: p.x, y: p.y } : null);
    });
    canvas.addEventListener('pointerup', (e) => {
      const d = down;
      down = null;
      if (!d || d.id !== e.pointerId || Math.hypot(e.clientX - d.x, e.clientY - d.y) > 6 || performance.now() - d.t > 450 || !this.onPick) return;
      const p = intersect(e.clientX, e.clientY);
      if (p) this.onPick(p.x, p.y, { shiftKey: e.shiftKey || d.shift });
    });
  }

  render() {
    if (!this.visible) return;
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
