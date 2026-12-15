import { el, row, button, segmented, animate, clip, fetchJSON, pointerVerb, interpQpos } from './shared/util.js';
import { Hud, HintPill } from './shared/hud.js';
import { ApartmentMinimap } from './minimap.js';
import { MicroDuckApartmentSim } from './sim/apartment_env.js';

const CLICK_MODES = [
  { value: 'single', label: 'Click to go', title: 'Click anywhere in the apartment to navigate (Shift+click to queue)' },
  { value: 'queue', label: 'Queue', title: 'Click appends waypoints to build a custom route' },
  { value: 'drop', label: 'Drop litter', title: 'Click the floor to drop a new obstacle live in front of MicroDuck!' },
];

const DROP_COLORS = [
  [0.74, 0.30, 0.24, 1],
  [0.24, 0.48, 0.68, 1],
  [0.86, 0.64, 0.18, 1],
  [0.24, 0.62, 0.46, 1],
  [0.72, 0.52, 0.32, 1],
  [0.92, 0.44, 0.14, 1],
];

const MAX_WAYPOINTS = 32;

export class ApartmentController {
  constructor({ view, panel, stage, assets }) {
    Object.assign(this, { view, panel, stage, A: assets, meta: assets.meta, policies: assets.policies });
    this.DT = this.meta.control_dt;
    this.LOW_PER_HIGH = this.meta.low_steps_per_high || this.meta.maze?.low_steps_per_high || 25;

    this.env = new MicroDuckApartmentSim(assets.M, assets.meta, assets.openFloorMjb);
    this.prevQ = new Float64Array(this.env.sim.nq);
    this.curQ = new Float64Array(this.env.sim.nq);
    this.drawQ = new Float64Array(this.env.sim.nq);

    const trainedSeed = this.policies.nCfg?.layout_seed || 10000;
    this.S = {
      trainedSeed,
      seed: trainedSeed,
      clutterSeed: 500001,
      clutterCount: 12,
      clickMode: 'single',
      autoRouteRooms: false,
      speed: 1,
      paused: false,
      acc: 0,
      lowStep: 0,
      highCountdown: 0,
      simTime: 0,
      waypoints: [],
      activeIdx: 0,
      atGoalSteps: 0,
      curCmd: [0, 0],
      cols: 0,
      falls: 0,
      cue: '',
      cueUntil: 0,
      hist: [],
      apt: null,
      loading: false,
    };

    // Stage overlays: shared HUD & HintPill + minimap, timer, live stereo duck-eye PiP
    const vc = this.policies.vCfg || { height: 24, width: 24, views: 2 };
    this.timePill = el('div', { class: 'stage-time with-map', text: '0.0 s' });
    this.eyeCanvases = [
      el('canvas', { width: vc.width, height: vc.height }),
      el('canvas', { width: vc.width, height: vc.height }),
    ];
    this.eyeCtxs = this.eyeCanvases.map(c => c.getContext('2d'));
    this.eyeImgData = this.eyeCtxs.map(c => c.createImageData(vc.width, vc.height));
    this.stereoPip = el('div', { class: 'stereo-pip' },
      el('div', { class: 'stereo-pip-head' },
        el('span', { text: 'Stereo Eyes' }),
        el('span', { text: `${vc.views}×${vc.height}×${vc.width}` }),
      ),
      el('div', { class: 'stereo-pip-canvases' },
        el('div', { class: 'stereo-eye-wrap' }, this.eyeCanvases[0], el('span', { text: 'Left eye' })),
        el('div', { class: 'stereo-eye-wrap' }, this.eyeCanvases[1], el('span', { text: 'Right eye' })),
      ),
    );

    this.mapCanvas = el('canvas', {
      class: 'minimap',
      'aria-label': 'Interactive 2D apartment map',
      title: 'Click floorplan to navigate · Shift+click to queue',
    });
    stage.append(this.timePill, this.stereoPip, this.mapCanvas);

    this.minimap = new ApartmentMinimap(this.mapCanvas);
    this.hud = new Hud(stage);
    this.hint = new HintPill(stage, 7);

    this.mapCanvas.addEventListener('click', (e) => {
      const r = this.mapCanvas.getBoundingClientRect();
      this.handleWorldClick(...this.minimap.toWorld(e.clientX - r.left, e.clientY - r.top), e.shiftKey);
    });
    view.onPick = (x, y, opts) => this.handleWorldClick(x, y, !!opts?.shiftKey);
    view.onHover = (pt) => this.handleHover(pt);

    this.buildPanel();
    this.bindKeys();
    this.loadApartment(this.S.seed, this.S.clutterSeed, true);

    animate((dt, now) => {
      if (!view.visible) return;
      this.tick(dt, now);
      view.render();
    });
  }

  setCue(text, ms = 1800) {
    this.S.cue = text;
    this.S.cueUntil = text ? performance.now() + ms : 0;
  }

  async loadApartment(seed, clutterSeed = seed, autoStartTour = true) {
    if (this.S.loading) return;
    this.S.loading = true;
    try {
      const n = this.S.clutterCount;
      const url = `/api/apartment?seed=${seed}&clutter_min=${n}&clutter_max=${n}&clutter_seed=${clutterSeed}`;
      const apt = await fetchJSON(url);
      this.S.seed = seed;
      this.S.clutterSeed = clutterSeed;
      this.S.apt = apt;
      if (this.seedInput) this.seedInput.value = String(seed);

      // Keep pure zero-waypoint direct cross-room navigation on trained floorplan; auto-enable doorway assist on unseen layouts
      const unseenLayout = seed !== this.S.trainedSeed;
      if (unseenLayout && !this.S.autoRouteRooms) {
        this.S.autoRouteRooms = true;
        if (this.autoCb) this.autoCb.checked = true;
      }

      this.env.setApartment(apt);
      const clutterMeshes = this.view.setApartment(apt);
      this.env.bindClutterMeshes(clutterMeshes);
      this.resetEpisode(autoStartTour);
      const nLit = apt.clutter_boxes.length + apt.clutter_cyls.length + apt.clutter_spheres.length;
      this.hint.show(`${pointerVerb()} anywhere on the floor or map to navigate · Apt #${seed} (${nLit} clutter obstacles)`, 'click');
    } finally {
      this.S.loading = false;
    }
  }

  resetEpisode(loadTour = false, cue = '') {
    const apt = this.S.apt;
    if (!apt) return;
    this.policies.resetWalker();
    const [sx, sy] = apt.tour_start_xy;
    this.env.reset(sx, sy, apt.tour_start_yaw);
    this.prevQ.set(this.env.sim.qpos);
    this.curQ.set(this.env.sim.qpos);
    this.drawQ.set(this.env.sim.qpos);
    this.view.robot.set(this.drawQ);
    this.view.clearTrail();
    this.view.pushTrail(sx, sy);

    Object.assign(this.S, {
      acc: 0, lowStep: 0, highCountdown: 0, simTime: 0,
      atGoalSteps: 0, cols: 0, falls: 0, curCmd: [0, 0], hist: [],
    });
    this.setCue(cue);
    if (loadTour) this.setWaypoints(apt.tour_waypoints.map(p => [p[0], p[1]]), 0);
    else this.setWaypoints([], 0);
    if (this.view.follow) this.view.resetCamera(true, this.env.kin);
    const st0 = this.updateStereoVision(true);
    this.prevStereoCHW = [new Float32Array(st0[0]), new Float32Array(st0[1])];
  }

  setWaypoints(wps, activeIdx = 0) {
    Object.assign(this.S, { waypoints: wps, activeIdx, atGoalSteps: 0, highCountdown: 0 });
    this.renderWaypointList();
  }

  removeWaypoint(idx) {
    const wps = this.S.waypoints.filter((_, i) => i !== idx);
    this.setWaypoints(wps, Math.min(this.S.activeIdx, Math.max(0, wps.length - 1)));
  }

  atFinalGoal(x = this.env.kin.x, y = this.env.kin.y) {
    const { waypoints: wps, activeIdx, apt } = this.S;
    if (!apt || !wps.length || activeIdx !== wps.length - 1) return false;
    const g = wps[wps.length - 1];
    return Math.hypot(x - g[0], y - g[1]) <= apt.goal_radius;
  }

  handleHover(pt) {
    if (!pt || !this.S.apt || !this.env.inFootprint(pt.x, pt.y, 0.04)) { this.view.setHover(null); return; }
    const isDrop = this.S.clickMode === 'drop';
    const valid = isDrop
      ? Math.hypot(pt.x - this.env.kin.x, pt.y - this.env.kin.y) > 0.22
      : this.env.isFreePoint(pt.x, pt.y);
    this.view.setHover(pt, valid, isDrop);
  }

  dropObstacleAt(wx, wy) {
    const apt = this.S.apt;
    if (!apt) return;
    if (Math.hypot(wx - this.env.kin.x, wy - this.env.kin.y) < 0.20) {
      this.setCue('drop obstacle slightly further from MicroDuck', 1500);
      return;
    }
    const rgba = DROP_COLORS[Math.floor(Math.random() * DROP_COLORS.length)];
    const u = Math.random();
    if (u < 0.55) {
      const sx = 0.065 + Math.random() * 0.035;
      const sy = 0.055 + Math.random() * 0.030;
      const sz = 0.045 + Math.random() * 0.025;
      const yaw = (Math.random() - 0.5) * Math.PI;
      const mesh = this.view.addDroppedVisual({ type: 'box', cx: wx, cy: wy, cz: sz, sx, sy, sz, yaw, rgba });
      this.env.addDroppedObstacle({ shape: 'box', cx: wx, cy: wy, sx, sy, yaw, kind: 'clutter', label: 'dropped_box' }, mesh);
    } else if (u < 0.82) {
      const r = 0.060 + Math.random() * 0.025;
      const hh = 0.050 + Math.random() * 0.025;
      const mesh = this.view.addDroppedVisual({ type: 'cyl', cx: wx, cy: wy, cz: hh, r, half_h: hh, rgba });
      this.env.addDroppedObstacle({ shape: 'circle', cx: wx, cy: wy, sx: r, sy: r, yaw: 0, kind: 'clutter', label: 'dropped_cyl' }, mesh);
    } else {
      const r = 0.058 + Math.random() * 0.016;
      const mesh = this.view.addDroppedVisual({ type: 'sphere', cx: wx, cy: wy, cz: r, r, rgba });
      this.env.addDroppedObstacle({ shape: 'circle', cx: wx, cy: wy, sx: r, sy: r, yaw: 0, kind: 'clutter', label: 'dropped_ball' }, mesh);
    }
    this.S.highCountdown = 0;
    this.setCue('obstacle dropped — stereo vision sees it live', 1800);
  }

  handleWorldClick(wx, wy, shiftKey) {
    const apt = this.S.apt;
    if (!apt || !this.env.inFootprint(wx, wy, 0.05)) return;

    if (this.S.clickMode === 'drop' && !shiftKey) {
      this.dropObstacleAt(wx, wy);
      return;
    }

    const pt = this.env.snapToFree(wx, wy);
    const from = [this.env.kin.x, this.env.kin.y];
    const queue = shiftKey || this.S.clickMode === 'queue';
    const seg = (a, b) => this.S.autoRouteRooms ? this.env.roomRoute(a, b) : [b];

    if (queue && this.S.waypoints.length) {
      const prevLen = this.S.waypoints.length;
      const pts = seg(this.S.waypoints[prevLen - 1], pt);
      for (const p of pts) if (this.S.waypoints.length < MAX_WAYPOINTS) this.S.waypoints.push(p);
      const prevLast = this.S.waypoints[prevLen - 1];
      const nearEnd = Math.hypot(from[0] - prevLast[0], from[1] - prevLast[1]) <= apt.goal_radius * 1.25;
      this.setWaypoints(this.S.waypoints, this.S.activeIdx >= prevLen - 1 && nearEnd ? prevLen : this.S.activeIdx);
    } else {
      this.setWaypoints(seg(from, pt), 0);
    }
    const rm = this.env.roomOfPoint(pt[0], pt[1]);
    if (rm) this.setCue(`navigating to ${rm}`, 1400);
    this.hint.done();
  }

  randomRoomGoal() {
    const S = this.S;
    if (!S.apt) return;
    const rnames = Object.keys(S.apt.rooms);
    const curRoom = this.env.roomOfPoint(this.env.kin.x, this.env.kin.y);
    const others = rnames.filter(r => r !== curRoom);
    const dstRoom = others[Math.floor(Math.random() * others.length)];
    const pt = this.env.sampleFreeInRoom(dstRoom);
    this.setWaypoints(S.autoRouteRooms ? this.env.roomRoute([this.env.kin.x, this.env.kin.y], pt) : [pt], 0);
    this.setCue(`direct goal → ${dstRoom}`, 1800);
    this.hint.done();
  }

  buildPanel() {
    const S = this.S;
    const host = el('div', { class: 'sim-controls' });

    this.seedInput = el('input', { type: 'number', value: S.seed, 'aria-label': 'Apartment seed' });
    this.seedInput.addEventListener('change', () => {
      const ns = Math.max(0, parseInt(this.seedInput.value, 10) || 0);
      this.loadApartment(ns, ns, true);
    });
    const newAptBtn = button('New Apt', () => {
      const ns = Math.floor(Math.random() * 90000) + 10000;
      this.loadApartment(ns, ns, true);
    }, { class: 'inline-btn primary', title: 'Generate a fresh procedural 6-room L-shaped apartment + floor litter' });
    const scatterBtn = button('Scatter', () => {
      const cs = Math.floor(Math.random() * 90000) + 10000;
      this.loadApartment(S.seed, cs, false);
    }, { class: 'inline-btn', title: 'Keep this apartment floorplan and re-randomize all floor clutter obstacles' });

    const clutOut = el('output', { text: `${S.clutterCount}` });
    const clutInp = el('input', { type: 'range', min: 0, max: 24, step: 1, value: S.clutterCount, 'aria-label': 'Floor litter obstacles' });
    clutInp.addEventListener('input', () => {
      S.clutterCount = +clutInp.value;
      clutOut.textContent = `${S.clutterCount}`;
    });
    clutInp.addEventListener('change', () => this.loadApartment(S.seed, S.clutterSeed, false));

    const clickSeg = segmented(CLICK_MODES, S.clickMode, (v) => {
      S.clickMode = v;
      this.view.setHover(null);
      this.mapCanvas.classList.toggle('drop-mode', v === 'drop');
      if (v === 'drop') this.hint.show(`${pointerVerb()} the floor to drop a box, barrel, or ball in MicroDuck's path`, 'click');
    }, { small: true, label: 'Click action' });

    this.autoCb = el('input', { type: 'checkbox', checked: S.autoRouteRooms });
    this.autoCb.addEventListener('change', () => { S.autoRouteRooms = this.autoCb.checked; });

    this.wpCountEl = el('span', { class: 'wp-count', text: 'none' });
    this.wpListEl = el('div', { class: 'wp-list' });

    host.append(
      row('Apartment layout', el('div', { class: 'seed-row' }, this.seedInput, newAptBtn, scatterBtn)),
      el('div', { class: 'row slider' }, el('span', { text: 'Floor litter obstacles' }), clutInp, clutOut),
      row('Click action', clickSeg.el),
      el('label', { class: 'check-row' }, this.autoCb, el('span', { text: 'Auto-route through doorways (off = pure direct)' })),
      row('Actions', el('div', { class: 'sim-buttons' },
        button('Random room', () => this.randomRoomGoal(), { class: 'primary' }),
        button('6-Room tour', () => { if (S.apt) this.setWaypoints(S.apt.tour_waypoints.map(p => [p[0], p[1]]), 0); }),
        button('Clear', () => this.setWaypoints([], 0)),
      )),
      el('div', { class: 'row' },
        el('div', { class: 'row-head' }, el('span', { text: 'Waypoints' }), this.wpCountEl),
        this.wpListEl,
      ),
    );

    this.pauseBtn = button('Pause', () => this.togglePause(), { title: 'Pause or resume (Space)' });
    const resetBtn = button('↺ Reset', () => this.resetEpisode(true), { title: 'Reset to start (R)' });
    this.speedBtn = button('1×', () => {
      S.speed = { 1: 2, 2: 0.5, 0.5: 1 }[S.speed];
      this.speedBtn.textContent = `${S.speed}×`;
    }, { title: 'Toggle simulation speed' });
    this.camBtn = button('Follow', () => {
      const next = !this.view.follow;
      this.view.resetCamera(next, this.env.kin);
      this.camBtn.textContent = next ? 'Overview' : 'Follow';
    }, { title: 'Toggle Overview / Follow camera' });

    this.panel.append(
      host,
      el('div', { class: 'sim-footer' }, el('div', { class: 'sim-actions' }, this.pauseBtn, resetBtn, this.speedBtn, this.camBtn)),
    );
  }

  togglePause() {
    this.S.paused = !this.S.paused;
    this.pauseBtn.textContent = this.S.paused ? 'Play' : 'Pause';
  }

  renderWaypointList() {
    if (!this.wpListEl) return;
    const { waypoints: wps, activeIdx } = this.S;
    this.wpCountEl.textContent = wps.length ? `${Math.min(activeIdx + 1, wps.length)} / ${wps.length}` : 'none';
    this.wpListEl.replaceChildren();
    if (!wps.length) {
      this.wpListEl.append(el('div', { class: 'wp-empty', text: 'Click anywhere on the floor or map to set a target.' }));
      return;
    }

    wps.forEach((wp, i) => {
      const state = i < activeIdx ? 'done' : i === activeIdx ? 'active' : 'queued';
      const rm = this.env.roomOfPoint(wp[0], wp[1]) || '';
      const del = button('×', (e) => { e.stopPropagation(); this.removeWaypoint(i); }, { class: 'wp-del', title: 'Remove waypoint' });
      const item = el('div', { class: `wp-item ${state}` },
        el('i', { class: 'wp-dot' }),
        el('span', { class: 'wp-idx', text: `#${i + 1}` }),
        rm ? el('span', { class: 'wp-room', text: rm }) : null,
        el('span', { class: 'wp-coords', text: `(${wp[0].toFixed(2)}, ${wp[1].toFixed(2)})` }),
        del,
      );
      item.addEventListener('click', () => this.setWaypoints(wps, i));
      this.wpListEl.append(item);
    });
    this.wpListEl.querySelector('.wp-item.active')?.scrollIntoView({ block: 'nearest' });
  }

  bindKeys() {
    window.addEventListener('keydown', (e) => {
      if (e.target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
      if (e.code === 'Space') { e.preventDefault(); this.togglePause(); }
      else if (e.code === 'KeyR' && !e.metaKey && !e.ctrlKey) { e.preventDefault(); this.resetEpisode(true); }
      else if (e.code === 'KeyN' && !e.metaKey && !e.ctrlKey) {
        const ns = Math.floor(Math.random() * 90000) + 10000;
        this.loadApartment(ns, ns, true);
      }
    });
  }

  updateStereoVision(drawEyes = true) {
    const cap = this.view.captureStereoEyes(this.env.kin);
    if (drawEyes) {
      const W = cap.width, H = cap.height;
      for (let vi = 0; vi < 2; vi++) {
        const src = cap.eyeRGBA[vi];
        const dst = this.eyeImgData[vi].data;
        for (let y = 0; y < H; y++) {
          const sOff = (H - 1 - y) * W * 4;
          const dOff = y * W * 4;
          dst.set(src.subarray(sOff, sOff + W * 4), dOff);
        }
        this.eyeCtxs[vi].putImageData(this.eyeImgData[vi], 0, 0);
      }
    }
    return cap.stereoCHW;
  }

  stepHighPolicy() {
    const S = this.S;
    const wps = S.waypoints;
    if (!this.policies.hasNav || !wps.length) {
      S.curCmd = [0, 0];
      this.updateStereoVision(true);
      return;
    }

    const k = this.env.kin;
    while (S.activeIdx < wps.length - 1 && Math.hypot(k.x - wps[S.activeIdx][0], k.y - wps[S.activeIdx][1]) <= 0.24) {
      S.activeIdx++;
      this.renderWaypointList();
    }

    const stereoCHW = this.updateStereoVision(true);
    if (!this.prevStereoCHW) this.prevStereoCHW = [new Float32Array(stereoCHW[0]), new Float32Array(stereoCHW[1])];
    const viewsIn = (this.policies.vCfg && this.policies.vCfg.views >= 4)
      ? [stereoCHW[0], stereoCHW[1], this.prevStereoCHW[0], this.prevStereoCHW[1]]
      : stereoCHW;
    const goal = wps[S.activeIdx];
    const out = this.policies.stepNavStereo(k, viewsIn, goal[0], goal[1]);
    this.prevStereoCHW[0].set(stereoCHW[0]);
    this.prevStereoCHW[1].set(stereoCHW[1]);
    S.curCmd = out.cmd;
  }

  controlStep() {
    const S = this.S;
    if (S.highCountdown <= 0) {
      this.stepHighPolicy();
      S.highCountdown = this.LOW_PER_HIGH;
    }
    S.highCountdown--;

    const a14 = this.policies.stepWalker(this.env.proprio, S.curCmd[0], S.curCmd[1]);
    const fell = this.env.stepLow(a14);
    S.lowStep++;
    S.simTime += this.DT;
    if (this.env.hitObs) S.cols++;
    this.prevQ.set(this.curQ);
    this.curQ.set(this.env.sim.qpos);

    if (fell) {
      S.falls++;
      const k = this.env.kin;
      const [rx, ry] = this.env.snapToFree(k.x, k.y);
      this.policies.resetWalker();
      this.env.reset(rx, ry, k.yaw);
      this.prevQ.set(this.env.sim.qpos);
      this.curQ.set(this.env.sim.qpos);
      S.highCountdown = 0;
      this.setCue('fell over — recovering upright', 1400);
      return;
    }

    const k = this.env.kin;
    if (this.atFinalGoal(k.x, k.y)) S.atGoalSteps++;

    if (S.lowStep % 4 === 0) {
      const wp = S.waypoints[S.activeIdx];
      this.view.pushTrail(k.x, k.y);
      S.hist.push({ t: S.lowStep, a: wp ? Math.hypot(k.x - wp[0], k.y - wp[1]) : 0, b: S.curCmd[0] });
      if (S.hist.length > 220) S.hist.shift();
    }
  }

  tick(dt, now) {
    const S = this.S;
    if (!S.apt) return;

    if (!S.paused) {
      S.acc += dt * S.speed;
      const maxSteps = Math.ceil(6 * S.speed);
      let n = 0;
      for (; S.acc >= this.DT && n < maxSteps; n++) { this.controlStep(); S.acc -= this.DT; }
      if (n === maxSteps) S.acc = 0;
    }

    const q = interpQpos(this.prevQ, this.curQ, clip(S.acc / this.DT, 0, 1), this.drawQ);
    this.view.robot.set(q);
    this.view.updateFollow(this.env.kin);
    this.view.setWaypoints(S.waypoints, S.activeIdx, this.atFinalGoal(q[0], q[1]), now / 1000, [q[0], q[1]]);

    if (now - (this.lastStats || 0) > 85) { this.lastStats = now; this.renderStats(now); }
  }

  renderStats(now) {
    const S = this.S, k = this.env.kin;
    this.timePill.textContent = `${S.simTime.toFixed(1)} s · Apt #${S.seed}`;

    const wp = S.waypoints[S.activeIdx];
    const dist = wp ? Math.hypot(k.x - wp[0], k.y - wp[1]) : 0;
    const atFinal = this.atFinalGoal(k.x, k.y);
    const curRoom = this.env.roomOfPoint(k.x, k.y) || 'hall';
    const dwellSec = (S.atGoalSteps * this.DT).toFixed(1);
    const wpPart = S.waypoints.length > 1
      ? `WP <b>${S.activeIdx + 1}/${S.waypoints.length}</b>`
      : wp ? `Room <b>${curRoom}</b>` : 'Idle';
    const progress = S.waypoints.length > 1
      ? (S.activeIdx + (atFinal ? 1 : clip(1 - dist / 1.5, 0, 0.95))) / S.waypoints.length
      : wp ? clip(1 - dist / 2.4, 0, 1) : 0;
    const state = (S.cue && now < S.cueUntil) ? S.cue
      : !wp ? 'click floor or map to set a goal'
      : atFinal ? `reached goal (${dwellSec}s) · bumps ${S.cols}`
      : Math.abs(S.curCmd[1]) > 0.45 ? `turning · ${curRoom} · bumps ${S.cols}`
      : `navigating · ${curRoom} · bumps ${S.cols}`;

    const cmdText = `cmd <b>${S.curCmd[0].toFixed(2)}</b> m/s · ω <b>${S.curCmd[1] >= 0 ? '+' : ''}${S.curCmd[1].toFixed(2)}</b> rad/s`;
    this.hud.update({
      primaryHtml: `${wpPart} · dist <b>${wp ? `${dist.toFixed(2)} m` : '—'}</b>`,
      meter: progress, state, cmdText, hist: S.hist, legendA: 'distance (m)', legendB: 'cmd vx',
    });

    this.minimap.draw({
      apt: S.apt,
      extraObstacles: this.env.extraObstacles,
      kin: k,
      trail: this.view.trail,
      waypoints: S.waypoints,
      activeIdx: S.activeIdx,
    });
  }

  state() {
    const S = this.S, k = this.env.kin, wp = S.waypoints[S.activeIdx];
    return {
      seed: S.seed, clutterSeed: S.clutterSeed,
      room: this.env.roomOfPoint(k.x, k.y),
      paused: S.paused, speed: S.speed,
      lowStep: S.lowStep, simTime: +S.simTime.toFixed(2),
      cols: S.cols, falls: S.falls,
      x: +k.x.toFixed(3), y: +k.y.toFixed(3), yaw: +k.yaw.toFixed(3),
      upright: +k.upright.toFixed(3), trunkH: +k.trunkH.toFixed(3),
      waypoints: S.waypoints.length, activeIdx: S.activeIdx,
      distToActive: wp ? +Math.hypot(k.x - wp[0], k.y - wp[1]).toFixed(3) : null,
      atGoalSteps: S.atGoalSteps, cmd: S.curCmd.map(v => +v.toFixed(3)),
      finite: this.env.sim.qpos.every(Number.isFinite),
    };
  }
}
