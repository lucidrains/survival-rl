import * as THREE from 'three';
import { View, TEAL, CORAL } from './shared/view.js';
import { loadMicroDuckMeshes, MicroDuckRobot, createWaypointOverlay, updateWaypointOverlay } from './shared/robot.js';

const OPTIONS = {
  background: [0xdde4e1, 0x1a1e1d],
  fog: [12, 34],
  fov: 42,
  near: 0.02,
  far: 80,
  minDistance: 0.4,
  maxDistance: 12.0,
  hemi: [0x8e9694, 1.45],
  sun: 1.55,
  sunColor: 0xfff9f0,
  rimIntensity: 0.40,
  rimPos: [-2.2, 2.4, 2.6],
  exposure: 1.02,
  shadow: { size: 2048, extent: 2.8, far: 14, bias: -0.0003 },
  trailZ: 0.007,
  trailLen: 1200,
  trailOpacity: 0.72,
  floor: { size: 24, z: -0.001, px: 256, step: 256, fill: ['#dde3e0', '#2a302f'], major: ['#cdd5d1', '#38403e'], repeat: 40 },
};

const MAX_PINS = 32;

export class ApartmentView extends View {
  static async create(stage, visionCfg) {
    return new ApartmentView(stage, await loadMicroDuckMeshes(), visionCfg);
  }

  constructor(stage, assets, visionCfg) {
    super(stage, OPTIONS);
    this.visionCfg = visionCfg || {
      height: 24, width: 24, stereo_baseline: 0.07,
      cam_fwd_offset: 0.05, cam_height: 0.21, cam_fovy: 100.0, cam_elev_deg: -25.0,
    };
    this.follow = false;
    this.sun.position.set(1.8, -1.5, 4.4);

    this.robot = new MicroDuckRobot(this.scene, assets);

    this.aptGroup = new THREE.Group();
    this.extraClutterGroup = new THREE.Group();
    this.scene.add(this.aptGroup, this.extraClutterGroup);

    this.boxGeo = new THREE.BoxGeometry(1, 1, 1);
    this.cylGeo = new THREE.CylinderGeometry(1, 1, 1, 20);
    this.cylGeo.rotateX(Math.PI / 2); // align cylinder axis to Z (matching MuJoCo)
    this.sphGeo = new THREE.SphereGeometry(1, 18, 14);
    this.matCache = new Map();

    this.wpOverlay = createWaypointOverlay(this.overlayGroup, MAX_PINS, 0.18);
    this.initStereoCapture();
    this.resetCamera(false);
  }

  initStereoCapture() {
    const vc = this.visionCfg;
    const H = vc.height, W = vc.width;
    const opts = { minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, format: THREE.RGBAFormat };
    this.eyeRT = [new THREE.WebGLRenderTarget(W, H, opts), new THREE.WebGLRenderTarget(W, H, opts)];
    this.eyeRGBA = [new Uint8Array(W * H * 4), new Uint8Array(W * H * 4)];
    this.stereoCHW = [new Float32Array(3 * H * W), new Float32Array(3 * H * W)];
    this.eyeSkyColor = new THREE.Color().setRGB(0.73, 0.77, 0.79, THREE.SRGBColorSpace);
    this.linToSrgb = new Uint8Array(256);
    for (let i = 0; i < 256; i++) {
      const c = i / 255;
      const s = c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
      this.linToSrgb[i] = Math.max(0, Math.min(255, Math.round(s * 255)));
    }

    this.eyeCams = [0, 1].map(() => {
      const cam = new THREE.PerspectiveCamera(vc.cam_fovy, W / H, 0.02, 12.0);
      cam.up.set(0, 0, 1);
      return cam;
    });
  }

  // Capture 2x24x24 stereo RGB frames from MicroDuck's left & right eyes for VisionSimba
  captureStereoEyes(kin) {
    const vc = this.visionCfg;
    const H = vc.height, W = vc.width;
    const halfB = 0.5 * vc.stereo_baseline;
    const pitch = (-vc.cam_elev_deg) * Math.PI / 180;
    const dirX = kin.cy * Math.cos(pitch);
    const dirY = kin.sy * Math.cos(pitch);
    const dirZ = -Math.sin(pitch);

    const prevRobotVis = this.robot.root.visible;
    const prevOverlayVis = this.overlayGroup.visible;
    const prevShadows = this.renderer.shadowMap.enabled;
    const prevBg = this.scene.background.clone();
    const prevFog = this.scene.fog;
    const prevTone = this.renderer.toneMapping;

    this.robot.root.visible = false;
    this.overlayGroup.visible = false;
    this.renderer.shadowMap.enabled = false;
    this.scene.background.copy(this.eyeSkyColor);
    this.scene.fog = null;
    this.renderer.toneMapping = THREE.NoToneMapping;

    const prevRT = this.renderer.getRenderTarget();
    const dys = [+halfB, -halfB];

    for (let vi = 0; vi < 2; vi++) {
      const dy = dys[vi];
      const ex = kin.x + vc.cam_fwd_offset * kin.cy - dy * kin.sy;
      const ey = kin.y + vc.cam_fwd_offset * kin.sy + dy * kin.cy;
      const ez = vc.cam_height;
      const cam = this.eyeCams[vi];
      cam.position.set(ex, ey, ez);
      cam.lookAt(ex + dirX, ey + dirY, ez + dirZ);
      cam.updateMatrixWorld();

      this.renderer.setRenderTarget(this.eyeRT[vi]);
      this.renderer.render(this.scene, cam);
      this.renderer.readRenderTargetPixels(this.eyeRT[vi], 0, 0, W, H, this.eyeRGBA[vi]);

      const rgba = this.eyeRGBA[vi];
      const lut = this.linToSrgb;
      for (let i = 0; i < rgba.length; i += 4) {
        rgba[i] = lut[rgba[i]];
        rgba[i + 1] = lut[rgba[i + 1]];
        rgba[i + 2] = lut[rgba[i + 2]];
      }
      const chw = this.stereoCHW[vi];
      const HW = H * W;
      for (let y = 0; y < H; y++) {
        const srcRow = (H - 1 - y) * W;
        const dstRow = y * W;
        for (let x = 0; x < W; x++) {
          const si = (srcRow + x) * 4;
          const di = dstRow + x;
          chw[di] = rgba[si] * (2 / 255) - 1;
          chw[HW + di] = rgba[si + 1] * (2 / 255) - 1;
          chw[2 * HW + di] = rgba[si + 2] * (2 / 255) - 1;
        }
      }
    }

    this.renderer.setRenderTarget(prevRT);
    this.renderer.toneMapping = prevTone;
    this.scene.fog = prevFog;
    this.scene.background.copy(prevBg);
    this.renderer.shadowMap.enabled = prevShadows;
    this.overlayGroup.visible = prevOverlayVis;
    this.robot.root.visible = prevRobotVis;

    return { stereoCHW: this.stereoCHW, eyeRGBA: this.eyeRGBA, width: W, height: H };
  }

  getMat(rgba, roughness = 0.78) {
    const k = `${rgba.map(v => Math.round(v * 255)).join(',')}_${roughness}`;
    if (!this.matCache.has(k)) {
      const col = new THREE.Color().setRGB(rgba[0], rgba[1], rgba[2], THREE.SRGBColorSpace);
      this.matCache.set(k, new THREE.MeshStandardMaterial({ color: col, roughness, metalness: 0.04 }));
    }
    return this.matCache.get(k);
  }

  addBoxMesh(parent, b, castShadow = true, roughness = 0.78) {
    const m = new THREE.Mesh(this.boxGeo, this.getMat(b.rgba, roughness));
    m.scale.set(2 * b.sx, 2 * b.sy, 2 * b.sz);
    m.position.set(b.cx, b.cy, b.cz);
    if (b.yaw) m.rotation.z = b.yaw;
    m.castShadow = castShadow;
    m.receiveShadow = true;
    parent.add(m);
    return m;
  }

  addCylMesh(parent, c, castShadow = true, roughness = 0.72) {
    const m = new THREE.Mesh(this.cylGeo, this.getMat(c.rgba, roughness));
    m.scale.set(c.r, c.r, 2 * c.half_h);
    m.position.set(c.cx, c.cy, c.cz);
    m.castShadow = castShadow;
    m.receiveShadow = true;
    parent.add(m);
    return m;
  }

  addSphMesh(parent, s, castShadow = true) {
    const m = new THREE.Mesh(this.sphGeo, this.getMat(s.rgba, 0.55));
    m.scale.set(s.r, s.r, s.r);
    m.position.set(s.cx, s.cy, s.cz);
    m.castShadow = castShadow;
    m.receiveShadow = true;
    parent.add(m);
    return m;
  }

  setApartment(apt) {
    this.aptGroup.clear();
    this.extraClutterGroup.clear();

    for (const p of apt.floor_patches) this.addBoxMesh(this.aptGroup, p, false, 0.90);
    for (const w of apt.outer_walls) this.addBoxMesh(this.aptGroup, w, true, 0.82);
    for (const c of apt.outer_caps) this.addBoxMesh(this.aptGroup, c, false, 0.65);
    for (const w of apt.interior_walls) this.addBoxMesh(this.aptGroup, w, true, 0.82);
    for (const c of apt.interior_caps) this.addBoxMesh(this.aptGroup, c, false, 0.65);
    for (const b of apt.vis_boxes) this.addBoxMesh(this.aptGroup, b, true, 0.72);
    for (const c of apt.vis_cyls) this.addCylMesh(this.aptGroup, c, true, 0.68);
    const clutterMeshes = [];
    for (const b of apt.clutter_boxes) clutterMeshes.push(this.addBoxMesh(this.aptGroup, b, true, 0.76));
    for (const c of apt.clutter_cyls) clutterMeshes.push(this.addCylMesh(this.aptGroup, c, true, 0.70));
    for (const s of apt.clutter_spheres) clutterMeshes.push(this.addSphMesh(this.aptGroup, s, true));
    return clutterMeshes;
  }

  addDroppedVisual(spec) {
    if (spec.type === 'box') return this.addBoxMesh(this.extraClutterGroup, spec, true, 0.76);
    if (spec.type === 'cyl') return this.addCylMesh(this.extraClutterGroup, spec, true, 0.70);
    return this.addSphMesh(this.extraClutterGroup, spec, true);
  }

  resetCamera(follow = this.follow, kin = null) {
    this.follow = follow;
    if (follow && kin) {
      this.controls.target.set(kin.x, kin.y, 0.12);
      this.camera.position.set(kin.x - 0.95, kin.y - 0.95, 0.92);
    } else {
      this.controls.target.set(0, 0, 0.05);
      this.camera.position.set(-2.35, -2.95, 3.65);
    }
    this.controls.update();
  }

  updateFollow(kin) {
    if (!this.follow) return;
    this.moveCamera(
      (kin.x - this.controls.target.x) * 0.14,
      (kin.y - this.controls.target.y) * 0.14,
      (0.12 - this.controls.target.z) * 0.14,
    );
  }

  setWaypoints(wps, activeIdx, atFinal, timeSec, robotXY) {
    updateWaypointOverlay(this.wpOverlay, wps, activeIdx, atFinal, timeSec, robotXY, { zPin: 0.008, zPath: 0.015 });
  }

  setHover(pt, valid = true, isDrop = false) {
    this.wpOverlay.hoverRing.visible = !!pt;
    if (!pt) return;
    this.wpOverlay.hoverRing.position.set(pt.x, pt.y, 0.009);
    this.wpOverlay.hoverRing.material.color.setHex(isDrop ? CORAL : valid ? TEAL : CORAL);
  }
}
