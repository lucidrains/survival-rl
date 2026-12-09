import { el, row, button, segmented, animate, clip, pointerVerb } from './util.js';
import { Hud, HintPill } from './hud.js';
import { Minimap } from './minimap.js';
import { MazeGrid, generateRandomMaze } from './maze.js';
import { MicroDuckEnv } from './sim/microduck_env.js';

// constants

const MODES = [
  { value: 'maze', label: 'Maze', title: 'Survival-RL waypoint navigation inside 3D mazes' },
  { value: 'open_floor', label: 'Open floor', title: 'Survival-RL 360° waypoint navigation on an open floor' },
  { value: 'velocity', label: 'Velocity', title: 'Direct SuperMimic 50 Hz velocity & turn driving' },
];

const MAZE_CLICKS = [
  { value: 'single', label: 'Click to go', title: 'Click sets destination immediately (Shift+click to queue)' },
  { value: 'queue', label: 'Queue', title: 'Click appends waypoints to build a multi-point route' },
  { value: 'walls', label: 'Edit walls', title: 'Click interior maze cells on the 3D floor or map to toggle walls live' },
];

const OPEN_CLICKS = [
  { value: 'single', label: 'Click to go', title: 'Click sets destination immediately (Shift+click to queue)' },
  { value: 'queue', label: 'Queue path', title: 'Click appends waypoints to build a multi-point route' },
];

const DRIVE_KEYS = new Set(['ArrowUp', 'KeyW', 'ArrowDown', 'KeyS', 'ArrowLeft', 'KeyA', 'ArrowRight', 'KeyD']);
const MAX_WAYPOINTS = 48;

// pose interpolation

function interpQpos(prev, cur, u, out) {
  for (let i = 0; i < 3; i++) out[i] = prev[i] + (cur[i] - prev[i]) * u;
  const sgn = prev[3] * cur[3] + prev[4] * cur[4] + prev[5] * cur[5] + prev[6] * cur[6] < 0 ? -1 : 1;
  const qw = prev[3] + (sgn * cur[3] - prev[3]) * u;
  const qx = prev[4] + (sgn * cur[4] - prev[4]) * u;
  const qy = prev[5] + (sgn * cur[5] - prev[5]) * u;
  const qz = prev[6] + (sgn * cur[6] - prev[6]) * u;
  const inv = 1 / (Math.hypot(qw, qx, qy, qz) || 1);
  out[3] = qw * inv; out[4] = qx * inv; out[5] = qy * inv; out[6] = qz * inv;
  for (let i = 7; i < cur.length; i++) out[i] = prev[i] + (cur[i] - prev[i]) * u;
  return out;
}

// controller

export class MicroDuckController {
  constructor({ view, panel, stage, assets }) {
    Object.assign(this, { view, panel, stage, A: assets, meta: assets.meta, policies: assets.policies });
    this.DT = this.meta.control_dt;

    const preset = this.meta.maze.presets.find(p => p.id === 'grand') || this.meta.maze.presets[0];
    this.S = {
      mode: this.policies.hasNav ? 'maze' : 'velocity',
      mazeId: preset.id,
      clickMode: 'single',
      autoRoute: true,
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
      manualCmd: [0.135, 0],
      keysHeld: new Set(),
      cue: '',
      cueUntil: 0,
      falls: 0,
      hist: [],
    };

    this.maze = this.makeMaze(preset.layout, preset.start_yaw);
    this.timePill = el('div', { class: 'stage-time', text: '0.0 s' });
    this.mapCanvas = el('canvas', {
      class: 'minimap',
      'aria-label': 'Interactive 2D map',
      title: 'Click to place waypoint · Shift+click to queue',
    });
    stage.append(this.timePill, this.mapCanvas);

    this.minimap = new Minimap(this.mapCanvas);
    this.hud = new Hud(stage);
    this.hint = new HintPill(stage);

    this.mapCanvas.addEventListener('click', (e) => {
      if (this.S.mode === 'velocity') return;
      const r = this.mapCanvas.getBoundingClientRect();
      this.handleWorldClick(...this.minimap.toWorld(e.clientX - r.left, e.clientY - r.top), e.shiftKey);
    });
    view.onPick = (x, y, opts) => { if (this.S.mode !== 'velocity') this.handleWorldClick(x, y, !!opts?.shiftKey); };
    view.onHover = (pt) => this.handleHover(pt);

    this.buildPanel();
    this.bindKeys();
    this.setMode(this.S.mode);

    animate((dt, now) => {
      if (!view.visible) return;
      this.tick(dt, now);
      view.render();
    });
  }

  // helpers

  makeMaze(layout, startYaw) {
    const m = this.meta.maze;
    return new MazeGrid(layout, m.cell_size, m.wall_height, startYaw, m.max_walls);
  }

  setCue(text, ms = 1400) {
    this.S.cue = text;
    this.S.cueUntil = text ? performance.now() + ms : 0;
  }

  atFinalGoal(x, y) {
    const { waypoints: wps, activeIdx } = this.S;
    if (!wps.length || activeIdx !== wps.length - 1) return false;
    const goal = wps[wps.length - 1];
    return Math.hypot(x - goal[0], y - goal[1]) <= this.meta.maze.goal_radius;
  }

  setWaypoints(wps, activeIdx = 0) {
    Object.assign(this.S, { waypoints: wps, activeIdx, atGoalSteps: 0, highCountdown: 0 });
    this.renderWaypointList();
  }

  // floor & minimap interaction

  handleHover(pt) {
    const { mode, clickMode } = this.S;
    if (!pt || mode === 'velocity') { this.view.setHover(null); return; }
    if (mode !== 'maze') { this.view.setHover(pt, true); return; }

    if (clickMode === 'walls') {
      const [r, c] = this.maze.cellOf(pt.x, pt.y);
      if (!this.maze.isInterior(r, c)) { this.view.setWallHover(null); return; }
      const { ok, isWall } = this.maze.canToggleWall(r, c, [this.env.kin.x, this.env.kin.y]);
      this.view.setWallHover([r * this.maze.cellSize, c * this.maze.cellSize], isWall, ok);
    } else {
      const free = this.maze.isFreeWorld(pt.x, pt.y);
      const [sx, sy] = free ? [pt.x, pt.y] : this.maze.snapToFree(pt.x, pt.y);
      this.view.setHover({ x: sx, y: sy }, free);
    }
  }

  handleWorldClick(wx, wy, shiftKey) {
    const S = this.S;
    if (S.mode === 'maze' && S.clickMode === 'walls' && !shiftKey) { this.toggleWallAt(wx, wy); return; }

    const queue = shiftKey || S.clickMode === 'queue';
    const pt = S.mode === 'maze' ? this.maze.snapToFree(wx, wy) : [wx, wy];
    const from = [this.env.kin.x, this.env.kin.y];
    const route = (a, b) => (S.mode === 'maze' && S.autoRoute) ? this.maze.bfsRoute(a, b) : [b];

    if (queue && S.waypoints.length) {
      const prevLen = S.waypoints.length;
      const seg = route(S.waypoints[prevLen - 1], pt);
      if (!seg) { this.setCue('unreachable cell (walled off)'); return; }
      for (const p of seg) if (S.waypoints.length < MAX_WAYPOINTS) S.waypoints.push(p);

      const prevLast = S.waypoints[prevLen - 1];
      const nearEnd = Math.hypot(from[0] - prevLast[0], from[1] - prevLast[1]) <= this.meta.maze.goal_radius * 1.25;
      this.setWaypoints(S.waypoints, S.activeIdx >= prevLen - 1 && nearEnd ? prevLen : S.activeIdx);
    } else {
      const pts = route(from, pt);
      if (!pts) { this.setCue('unreachable cell (walled off)'); return; }
      this.setWaypoints(pts, 0);
    }
    this.hint.done();
  }

  // panel ui

  buildPanel() {
    const S = this.S;
    const modes = this.policies.hasNav ? MODES : MODES.filter(m => m.value === 'velocity');
    this.modeSeg = segmented(modes, S.mode, v => this.setMode(v), { label: 'Environment mode' });
    this.controlsHost = el('div', { class: 'sim-controls' });

    this.pauseBtn = button('Pause', () => this.togglePause(), { title: 'Pause or resume (Space)' });
    const resetBtn = button('↺ Reset', () => this.newEpisode(true), { title: 'Reset to start (R)' });
    this.speedBtn = button('1×', () => {
      S.speed = { 1: 2, 2: 0.5, 0.5: 1 }[S.speed];
      this.speedBtn.textContent = `${S.speed}×`;
    }, { title: 'Toggle simulation speed' });
    this.camBtn = button('Follow', () => this.toggleCamera(), { title: 'Toggle Overview / Follow camera' });

    this.panel.append(
      row('Mode', this.modeSeg.el),
      this.controlsHost,
      el('div', { class: 'sim-footer' }, el('div', { class: 'sim-actions' }, this.pauseBtn, resetBtn, this.speedBtn, this.camBtn)),
    );
  }

  buildModeControls() {
    const S = this.S, host = this.controlsHost;
    host.replaceChildren();
    this.sliders = this.wpListEl = null;

    if (S.mode === 'velocity') return this.buildVelocityControls(host);
    if (S.mode === 'maze') this.buildMazeControls(host);
    else this.buildOpenControls(host);

    this.wpCountEl = el('span', { class: 'wp-count' });
    this.wpListEl = el('div', { class: 'wp-list' });
    host.append(el('div', { class: 'row' }, el('div', { class: 'row-head' }, el('span', { text: 'Waypoints' }), this.wpCountEl), this.wpListEl));
    this.renderWaypointList();
  }

  buildVelocityControls(host) {
    const S = this.S;
    const slider = (label, min, max, step, val, fmt, onInput) => {
      const out = el('output', { text: fmt(val) });
      const inp = el('input', { type: 'range', min, max, step, value: val, 'aria-label': label });
      inp.addEventListener('input', () => { const v = +inp.value; out.textContent = fmt(v); onInput(v); });
      host.append(el('div', { class: 'row slider' }, el('span', { text: label }), inp, out));
      return (v) => { inp.value = v; out.textContent = fmt(v); };
    };

    this.sliders = [
      slider('Forward speed (m/s)', 0, this.meta.vx_max, 0.005, S.manualCmd[0], v => v.toFixed(3), v => { S.manualCmd[0] = v; this.hint.done(); }),
      slider('Turn rate (rad/s)', -this.meta.w_max, this.meta.w_max, 0.02, S.manualCmd[1], v => (v >= 0 ? '+' : '') + v.toFixed(2), v => { S.manualCmd[1] = v; this.hint.done(); }),
    ];

    host.append(
      row('Quick commands', el('div', { class: 'sim-buttons' },
        button('Walk straight', () => this.setManualCommand(0.14, 0)),
        button('Turn left', () => this.setManualCommand(0.12, 0.72)),
        button('Turn right', () => this.setManualCommand(0.12, -0.72)),
        button('Random', () => this.randomCommand()),
        button('Stop', () => this.setManualCommand(0, 0)),
      )),
      el('div', { class: 'key-legend' },
        ...['W', 'A', 'S', 'D'].map(k => el('kbd', { text: k })),
        el('span', { text: ' or arrow keys to drive · Space to stop' }),
      ),
    );
    this.hint.show('Drive MicroDuck with sliders or WASD / arrow keys', 'drive');
  }

  buildMazeControls(host) {
    const S = this.S;
    const sel = el('select', { 'aria-label': 'Maze layout' });
    for (const p of this.meta.maze.presets) sel.append(el('option', { value: p.id, text: p.label }));
    for (const sz of [7, 9, 11]) sel.append(el('option', { value: `random_${sz}`, text: `Random Maze (${sz}×${sz})` }));
    sel.value = S.mazeId;
    sel.addEventListener('change', () => this.selectMaze(sel.value));

    const newBtn = button('New', () => {
      const sz = (S.mazeId === 'random_7' || S.mazeId === 'serpentine') ? 7 : (S.mazeId === 'random_11' || S.mazeId === 'grand') ? 11 : 9;
      sel.value = `random_${sz}`;
      this.selectMaze(sel.value);
    }, { class: 'inline-btn', title: 'Generate a fresh random solvable labyrinth' });

    const clickSeg = segmented(MAZE_CLICKS, S.clickMode, v => {
      S.clickMode = v;
      this.view.setHover(null);
      this.mapCanvas.classList.toggle('edit-walls', v === 'walls');
      if (v === 'walls') this.hint.show(`${pointerVerb()} any interior cell on the floor or map to add/remove a wall`, 'click');
    }, { small: true, label: 'Click action' });

    const autoCb = el('input', { type: 'checkbox', checked: S.autoRoute });
    autoCb.addEventListener('change', () => { S.autoRoute = autoCb.checked; });

    host.append(
      row('Maze layout', el('div', { class: 'maze-picker' }, el('label', { class: 'select' }, sel), newBtn)),
      row('Click action', clickSeg.el),
      el('label', { class: 'check-row' }, autoCb, el('span', { text: 'Auto-route clicks around maze walls' })),
      row('Actions', el('div', { class: 'sim-buttons' },
        button('Full tour', () => this.loadMazeTour(), { title: 'Navigate shortest corridor path to destination' }),
        button('Random goal', () => this.randomGoal()),
        button('Clear', () => this.clearWaypoints()),
      )),
    );
    this.hint.show(`${pointerVerb()} the floor or map to navigate · switch to Edit walls to customize`, 'click');
  }

  buildOpenControls(host) {
    const S = this.S;
    const clickSeg = segmented(OPEN_CLICKS, S.clickMode, v => { S.clickMode = v; }, { small: true, label: 'Waypoint input' });
    host.append(
      row('Waypoint input', clickSeg.el),
      row('Presets', el('div', { class: 'sim-buttons' },
        button('Random goal', () => this.randomGoal()),
        button('Square', () => this.loadOpenPreset('square')),
        button('Figure-8', () => this.loadOpenPreset('fig8')),
        button('Clear', () => this.clearWaypoints()),
      )),
    );
    this.hint.show(`${pointerVerb()} the floor or map to place a waypoint · Shift+click to queue`, 'click');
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
      const del = button('×', (e) => { e.stopPropagation(); this.removeWaypoint(i); }, { class: 'wp-del', title: 'Remove waypoint' });
      const item = el('div', { class: `wp-item ${state}` },
        el('i', { class: 'wp-dot' }),
        el('span', { class: 'wp-idx', text: `#${i + 1}` }),
        el('span', { class: 'wp-coords', text: `(${wp[0].toFixed(2)}, ${wp[1].toFixed(2)})` }),
        del,
      );
      item.addEventListener('click', () => this.setWaypoints(wps, i));
      this.wpListEl.append(item);
    });
    this.wpListEl.querySelector('.wp-item.active')?.scrollIntoView({ block: 'nearest' });
  }

  // maze selection & live wall editing

  selectMaze(id) {
    this.S.mazeId = id;
    if (id.startsWith('random_')) {
      const sz = parseInt(id.split('_')[1], 10) || 9;
      const { layout, startYaw } = generateRandomMaze(sz, sz, 0.16);
      this.maze = this.makeMaze(layout, startYaw);
    } else {
      const p = this.meta.maze.presets.find(x => x.id === id) || this.meta.maze.presets[0];
      this.maze = this.makeMaze(p.layout, p.start_yaw);
    }

    if (this.env && this.S.mode === 'maze') this.env.setMazeWalls(this.maze.wallList);
    this.view.setMaze(this.maze);
    this.newEpisode(true);
    this.view.overviewMaze(this.maze);
    this.camBtn.textContent = 'Follow';
  }

  toggleWallAt(wx, wy) {
    const S = this.S;
    const [r, c] = this.maze.cellOf(wx, wy);
    const res = this.maze.toggleWall(r, c, [this.env.kin.x, this.env.kin.y]);
    if (!res.ok) { this.setCue(`can't edit wall (${res.reason})`, 1200); return; }

    this.env.setMazeWalls(this.maze.wallList);
    this.view.setMaze(this.maze);
    this.setCue(res.isWall ? 'wall placed' : 'wall removed', 900);

    if (S.autoRoute && S.waypoints.length) {
      const tail = S.waypoints[S.waypoints.length - 1];
      const safe = this.maze.isFreeWorld(tail[0], tail[1], 0.03) ? tail : this.maze.snapToFree(tail[0], tail[1]);
      const route = this.maze.bfsRoute([this.env.kin.x, this.env.kin.y], safe);
      if (route) this.setWaypoints(route, 0);
      else this.setCue('destination walled off — open a passage!', 1800);
    }
    this.hint.done();
  }

  // keyboard controls

  bindKeys() {
    window.addEventListener('keydown', (e) => {
      if (e.target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
      if (e.code === 'KeyR' && !e.metaKey && !e.ctrlKey) { e.preventDefault(); this.newEpisode(true); return; }
      if (e.code === 'Space') {
        e.preventDefault();
        if (this.S.mode === 'velocity') this.setManualCommand(0, 0);
        else this.togglePause();
        return;
      }
      if (this.S.mode === 'velocity' && DRIVE_KEYS.has(e.code)) {
        e.preventDefault();
        this.S.keysHeld.add(e.code);
        this.applyHeldKeys();
        this.hint.done();
      }
    });
    window.addEventListener('keyup', (e) => {
      if (this.S.keysHeld.delete(e.code) && this.S.mode === 'velocity') this.applyHeldKeys();
    });
  }

  applyHeldKeys() {
    const held = this.S.keysHeld;
    if (!held.size) { this.setManualCommand(0, 0); return; }
    let vx = (held.has('ArrowUp') || held.has('KeyW')) ? 0.145 : 0;
    let w = ((held.has('ArrowLeft') || held.has('KeyA')) ? 0.78 : 0) - ((held.has('ArrowRight') || held.has('KeyD')) ? 0.78 : 0);
    if (held.has('ArrowDown') || held.has('KeyS')) { vx = 0; w = 0; }
    if (w !== 0 && vx === 0) vx = 0.11;
    this.setManualCommand(vx, w);
  }

  setManualCommand(vx, w) {
    this.S.manualCmd = [clip(vx, 0, this.meta.vx_max), clip(w, -this.meta.w_max, this.meta.w_max)];
    this.sliders?.forEach((set, i) => set(this.S.manualCmd[i]));
  }

  randomCommand() {
    const vx = Math.random() < 0.15 ? 0 : +(0.08 + 0.08 * Math.random()).toFixed(3);
    this.setManualCommand(vx, vx === 0 ? 0 : +((Math.random() * 2 - 1) * 0.80).toFixed(2));
  }

  // lifecycle & camera

  togglePause() {
    this.S.paused = !this.S.paused;
    this.pauseBtn.textContent = this.S.paused ? 'Play' : 'Pause';
  }

  toggleCamera() {
    const wp = this.S.waypoints[this.S.activeIdx] || null;
    if (this.view.follow) {
      if (this.S.mode === 'maze') this.view.overviewMaze(this.maze);
      else this.view.overviewOpen(this.curQ, wp);
      this.camBtn.textContent = 'Follow';
    } else {
      this.view.chase(this.curQ, wp);
      this.camBtn.textContent = 'Overview';
    }
  }

  setMode(mode) {
    const S = this.S;
    S.mode = mode;
    S.keysHeld.clear();
    if (mode !== 'maze' && S.clickMode === 'walls') S.clickMode = 'single';
    this.modeSeg.set(mode);

    this.env = new MicroDuckEnv(this.A.M, this.meta, this.A.models, mode);
    if (mode === 'maze') {
      this.env.setMazeWalls(this.maze.wallList);
      this.view.setMaze(this.maze);
    }
    this.view.setModeVisuals(mode);
    this.mapCanvas.hidden = mode === 'velocity';
    this.mapCanvas.classList.toggle('edit-walls', mode === 'maze' && S.clickMode === 'walls');
    this.timePill.classList.toggle('with-map', mode !== 'velocity');

    this.buildModeControls();
    this.newEpisode(true);

    if (mode === 'maze') { this.view.overviewMaze(this.maze); this.camBtn.textContent = 'Follow'; }
    else if (mode === 'open_floor') { this.view.overviewOpen(this.curQ, S.waypoints[0] || null); this.camBtn.textContent = 'Follow'; }
    else { this.view.chase(this.curQ, null); this.camBtn.textContent = 'Overview'; }
  }

  newEpisode(fromStart = false, cue = '') {
    const S = this.S;
    let x = 0, y = 0, yaw = 0;
    if (S.mode === 'maze') {
      if (fromStart) { [x, y] = this.maze.startXY(); yaw = this.maze.startYaw; }
      else { [x, y] = this.maze.snapToFree(this.env.kin.x, this.env.kin.y); yaw = this.env.kin.yaw; }
    } else if (!fromStart) {
      ({ x, y, yaw } = this.env.kin);
    }

    this.env.reset(x, y, yaw);
    this.policies.resetWalker();
    Object.assign(S, { lowStep: 0, highCountdown: 0, atGoalSteps: 0, hist: [] });
    this.setCue(cue);

    if (fromStart) {
      S.simTime = 0;
      if (S.mode === 'maze') this.setWaypoints(this.maze.defaultTour(), 0);
      else if (S.mode === 'open_floor') this.setWaypoints([[0.85, 0.35]], 0);
      else { S.waypoints = []; S.activeIdx = 0; this.setManualCommand(0.135, 0); }
    }

    const q = this.env.sim.qpos;
    if (this.prevQ?.length !== q.length) {
      this.prevQ = new Float64Array(q.length);
      this.curQ = new Float64Array(q.length);
      this.interpQ = new Float64Array(q.length);
    }
    this.prevQ.set(q);
    this.curQ.set(q);
    this.view.setRobot(this.curQ);
    this.view.clearTrail();
  }

  // waypoint presets

  removeWaypoint(idx) {
    const wps = this.S.waypoints.filter((_, i) => i !== idx);
    this.setWaypoints(wps, Math.min(this.S.activeIdx, Math.max(0, wps.length - 1)));
  }

  clearWaypoints() {
    this.setWaypoints([[this.env.kin.x, this.env.kin.y]], 0);
  }

  loadMazeTour() {
    const dest = this.maze.destXY();
    const target = Math.hypot(this.env.kin.x - dest[0], this.env.kin.y - dest[1]) < 0.35 ? this.maze.startXY() : dest;
    const route = this.maze.bfsRoute([this.env.kin.x, this.env.kin.y], target);
    if (!route) { this.setCue('no open path to goal'); return; }
    this.setWaypoints(route, 0);
  }

  loadOpenPreset(kind) {
    const { x, y } = this.env.kin, L = 0.85, R = 0.65;
    const wps = kind === 'square'
      ? [[x + L, y], [x + L, y + L], [x, y + L], [x, y]]
      : [[x + R, y + R * 0.6], [x + 2 * R, y], [x + R, y - R * 0.6], [x, y], [x - R, y + R * 0.6], [x - 2 * R, y], [x - R, y - R * 0.6], [x, y]];
    this.setWaypoints(wps, 0);
  }

  randomGoal() {
    const S = this.S, { x, y, yaw } = this.env.kin;
    if (S.mode !== 'maze') {
      const d = 0.6 + 1.1 * Math.random(), ang = yaw + (Math.random() * 2 - 1) * Math.PI;
      this.setWaypoints([[x + d * Math.cos(ang), y + d * Math.sin(ang)]], 0);
      return;
    }

    const cands = this.maze.freeList.filter(c => Math.hypot(c.xy[0] - x, c.xy[1] - y) > 0.45);
    for (let i = 0; i < 12 && cands.length; i++) {
      const p = cands[Math.floor(Math.random() * cands.length)];
      const gx = p.xy[0] + (Math.random() - 0.5) * 0.12, gy = p.xy[1] + (Math.random() - 0.5) * 0.12;
      const route = S.autoRoute ? this.maze.bfsRoute([x, y], [gx, gy]) : [this.maze.snapToFree(gx, gy)];
      if (route) { this.setWaypoints(route, 0); return; }
    }
  }

  // 50 hz simulation loop

  controlStep() {
    const S = this.S, env = this.env, kin = env.kin;

    if (S.mode === 'velocity') {
      S.curCmd = S.manualCmd.slice();
    } else {
      const adv = this.meta.maze.wp_advance_ratio * this.meta.maze.cell_size;
      let advanced = false;
      while (S.activeIdx < S.waypoints.length - 1 && Math.hypot(kin.x - S.waypoints[S.activeIdx][0], kin.y - S.waypoints[S.activeIdx][1]) <= adv) {
        S.activeIdx++;
        S.highCountdown = 0;
        advanced = true;
      }
      if (advanced) this.renderWaypointList();

      const wp = S.waypoints[S.activeIdx];
      if (!wp) {
        S.curCmd = [0, 0];
      } else if (S.highCountdown <= 0) {
        const useAnchor = S.mode === 'open_floor' || S.mazeId !== 'umaze';
        S.curCmd = this.policies.stepNav(env.navState, wp[0], wp[1], useAnchor).cmd;
        S.highCountdown = this.meta.low_steps_per_high;
      }
      S.highCountdown--;
    }

    const fell = env.stepLow(this.policies.stepWalker(env.proprio, S.curCmd[0], S.curCmd[1]));
    S.lowStep++;
    S.simTime += this.DT;
    this.prevQ.set(this.curQ);
    this.curQ.set(env.sim.qpos);

    if (fell) { S.falls++; this.newEpisode(false, 'fell over — resetting'); return; }
    if (S.mode !== 'velocity' && this.atFinalGoal(kin.x, kin.y)) S.atGoalSteps++;

    if (S.lowStep % 4 === 0) {
      const wp = S.waypoints[S.activeIdx];
      this.view.pushTrail(kin.x, kin.y);
      S.hist.push(S.mode === 'velocity'
        ? { t: S.lowStep, a: S.curCmd[0], b: Math.max(0, kin.linBx) }
        : { t: S.lowStep, a: wp ? Math.hypot(kin.x - wp[0], kin.y - wp[1]) : 0, b: S.curCmd[0] });
      if (S.hist.length > 220) S.hist.shift();
    }
  }

  tick(dt, now) {
    const S = this.S;
    if (!S.paused) {
      S.acc += dt * S.speed;
      const maxSteps = Math.ceil(6 * S.speed);
      let n = 0;
      for (; S.acc >= this.DT && n < maxSteps; n++) { this.controlStep(); S.acc -= this.DT; }
      if (n === maxSteps) S.acc = 0;
    }

    const q = interpQpos(this.prevQ, this.curQ, clip(S.acc / this.DT, 0, 1), this.interpQ);
    this.view.setRobot(q);

    if (S.mode === 'velocity') this.view.setCommand(q, S.curCmd[0], S.curCmd[1]);
    else this.view.setWaypoints(S.waypoints, S.activeIdx, this.atFinalGoal(q[0], q[1]), now / 1000, [q[0], q[1]]);

    if (now - (this.lastStats || 0) > 85) { this.lastStats = now; this.renderStats(now); }
  }

  renderStats(now) {
    const S = this.S, kin = this.env.kin;
    this.timePill.textContent = `${S.simTime.toFixed(1)} s`;
    const cmdText = `cmd <b>${S.curCmd[0].toFixed(2)}</b> m/s · ω <b>${S.curCmd[1] >= 0 ? '+' : ''}${S.curCmd[1].toFixed(2)}</b> rad/s`;

    if (S.mode === 'velocity') {
      const state = (S.cue && now < S.cueUntil) ? S.cue
        : (S.curCmd[0] < 0.01 && Math.abs(S.curCmd[1]) < 0.05) ? 'standing in place'
        : Math.abs(S.curCmd[1]) > 0.25 ? (S.curCmd[1] > 0 ? 'turning left' : 'turning right') : 'walking forward';
      this.hud.update({
        primaryHtml: `Step <b>${S.lowStep}</b> · v<sub>x</sub> <b>${kin.linBx.toFixed(2)}</b> m/s`,
        meter: clip(1 - Math.abs(kin.linBx - S.curCmd[0]) / 0.16, 0, 1),
        state, cmdText, hist: S.hist, legendA: 'target vx', legendB: 'actual vx',
      });
      return;
    }

    const wp = S.waypoints[S.activeIdx];
    const dist = wp ? Math.hypot(kin.x - wp[0], kin.y - wp[1]) : 0;
    const atFinal = this.atFinalGoal(kin.x, kin.y);
    const dwellSec = (S.atGoalSteps * this.DT).toFixed(1);
    const wpPart = S.waypoints.length > 1 ? `WP <b>${S.activeIdx + 1}/${S.waypoints.length}</b>` : `Dwell <b>${dwellSec}s</b>`;
    const progress = S.waypoints.length > 1
      ? (S.activeIdx + (atFinal ? 1 : clip(1 - dist / 0.8, 0, 0.95))) / S.waypoints.length
      : clip(S.atGoalSteps / 150, 0, 1);
    const state = (S.cue && now < S.cueUntil) ? S.cue
      : atFinal ? `dwelling at goal (${dwellSec}s)`
      : Math.abs(S.curCmd[1]) > 0.45 ? 'turning toward waypoint' : 'walking to waypoint';

    this.hud.update({
      primaryHtml: `${wpPart} · dist <b>${dist.toFixed(2)} m</b>`,
      meter: progress, state, cmdText, hist: S.hist, legendA: 'distance (m)', legendB: 'cmd vx',
    });

    this.minimap.draw({
      mode: S.mode, maze: this.maze, kin, trail: this.view.trail,
      waypoints: S.waypoints, activeIdx: S.activeIdx,
      editWalls: S.mode === 'maze' && S.clickMode === 'walls',
    });
  }

  state() {
    const S = this.S, kin = this.env.kin, wp = S.waypoints[S.activeIdx];
    return {
      mode: S.mode, mazeId: S.mazeId, mazeSize: `${this.maze.rows}x${this.maze.cols}`,
      wallCount: this.maze.wallList.length, paused: S.paused, speed: S.speed,
      lowStep: S.lowStep, simTime: +S.simTime.toFixed(2), falls: S.falls,
      x: +kin.x.toFixed(3), y: +kin.y.toFixed(3), yaw: +kin.yaw.toFixed(3),
      upright: +kin.upright.toFixed(3), trunkH: +kin.trunkH.toFixed(3),
      waypoints: S.waypoints.length, activeIdx: S.activeIdx,
      distToActive: wp ? +Math.hypot(kin.x - wp[0], kin.y - wp[1]).toFixed(3) : null,
      atGoalSteps: S.atGoalSteps, cmd: S.curCmd.map(v => +v.toFixed(3)),
      finite: this.env.sim.qpos.every(Number.isFinite),
    };
  }
}
