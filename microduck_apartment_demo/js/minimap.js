import { canvas2d, isDark } from './shared/util.js';

const ROOM_TINTS_LIGHT = { living: '#f1e5d1', kitchen: '#e8ebe2', bedroom: '#e7e3ee', study: '#e2e6e8', bathroom: '#d2e8f2', closet: '#eddac4' };
const ROOM_TINTS_DARK  = { living: '#332d25', kitchen: '#2a2e29', bedroom: '#2e2b35', study: '#282c2e', bathroom: '#21343d', closet: '#382c21' };

export class ApartmentMinimap {
  constructor(canvas) {
    this.canvas = canvas;
    this.view = { x0: -1.8, x1: 1.8, y0: -1.3, y1: 1.3, scale: 1, ox: 0, oy: 0 };
  }

  toWorld(px, py) {
    const v = this.view;
    return [v.x0 + (px - v.ox) / v.scale, v.y1 - (py - v.oy) / v.scale];
  }

  draw({ apt, extraObstacles, kin, trail, waypoints, activeIdx }) {
    const { x: ctx, W, H } = canvas2d(this.canvas, this.canvas.clientWidth || 244, this.canvas.clientHeight || 178);
    const dark = isDark();
    ctx.clearRect(0, 0, W, H);
    if (!apt) return;

    const x0 = -0.5 * apt.apt_w - 0.06, x1 = 0.5 * apt.apt_w + 0.06;
    const y0 = -0.5 * apt.apt_h - 0.06, y1 = 0.5 * apt.apt_h + 0.06;
    const pad = 6;
    const scale = Math.min((W - 2 * pad) / (x1 - x0), (H - 2 * pad) / (y1 - y0));
    const ox = (W - (x1 - x0) * scale) * 0.5;
    const oy = (H - (y1 - y0) * scale) * 0.5;
    this.view = { x0, x1, y0, y1, scale, ox, oy };

    const sx = (wx) => ox + (wx - x0) * scale;
    const sy = (wy) => oy + (y1 - wy) * scale;

    ctx.fillStyle = dark ? '#1d2220' : '#f4f6f5';
    ctx.fillRect(0, 0, W, H);

    // Room floor tints
    const tints = dark ? ROOM_TINTS_DARK : ROOM_TINTS_LIGHT;
    for (const [name, rm] of Object.entries(apt.rooms)) {
      ctx.fillStyle = tints[name] || (dark ? '#282d2b' : '#eee');
      ctx.fillRect(sx(rm.x0), sy(rm.y1), (rm.x1 - rm.x0) * scale, (rm.y1 - rm.y0) * scale);
    }

    // Draw all obstacles (outer L-shaped walls, interior walls, furniture, clutter + user-dropped litter)
    const obsList = extraObstacles?.length ? apt.obstacles_2d.concat(extraObstacles) : apt.obstacles_2d;
    for (const o of obsList) {
      const isOuter = o.label === 'outer_wall';
      ctx.fillStyle = isOuter ? (dark ? '#9c8b78' : '#322a24')
        : o.kind === 'wall' ? (dark ? '#7c6e60' : '#4a4038')
        : o.kind === 'furniture' ? (dark ? '#8d745a' : '#8b6f56')
        : '#d95f36';
      if (o.shape === 'circle') {
        ctx.beginPath();
        ctx.arc(sx(o.cx), sy(o.cy), Math.max(1.5, o.sx * scale), 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.save();
        ctx.translate(sx(o.cx), sy(o.cy));
        ctx.rotate(-o.yaw);
        ctx.fillRect(-o.sx * scale, -o.sy * scale, 2 * o.sx * scale, 2 * o.sy * scale);
        ctx.restore();
      }
    }

    // Room labels centered cleanly above floor/obstacles
    ctx.font = '700 8px ui-sans-serif, system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (const [name, rm] of Object.entries(apt.rooms)) {
      const lbl = name === 'bathroom' ? 'BATH' : name === 'closet' ? 'CLOSET' : name.toUpperCase();
      const lx = sx(rm.center[0]), ly = sy(rm.center[1]);
      ctx.fillStyle = dark ? 'rgba(255,255,255,0.48)' : 'rgba(25,28,26,0.52)';
      ctx.fillText(lbl, lx, ly);
    }
    ctx.textBaseline = 'alphabetic';

    // Trail
    if (trail?.count > 1) {
      ctx.beginPath();
      for (let i = 0; i < trail.count; i++) {
        const px = sx(trail.pos[3 * i]), py = sy(trail.pos[3 * i + 1]);
        if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py);
      }
      ctx.strokeStyle = dark ? 'rgba(46,196,172,0.65)' : 'rgba(17,145,126,0.55)';
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }

    // Active route
    if (activeIdx < waypoints.length) {
      ctx.beginPath();
      ctx.setLineDash([3, 3]);
      ctx.moveTo(sx(kin.x), sy(kin.y));
      for (let i = activeIdx; i < waypoints.length; i++) ctx.lineTo(sx(waypoints[i][0]), sy(waypoints[i][1]));
      ctx.strokeStyle = dark ? 'rgba(92,208,184,0.85)' : 'rgba(17,145,126,0.85)';
      ctx.lineWidth = 1.3;
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Waypoints
    waypoints.forEach(([wx, wy], i) => {
      const isDone = i < activeIdx, isActive = i === activeIdx;
      ctx.beginPath();
      ctx.arc(sx(wx), sy(wy), isActive ? 5.5 : 4.2, 0, Math.PI * 2);
      ctx.fillStyle = isDone ? '#22c55e' : isActive ? '#e5941a' : '#11917e';
      ctx.fill();
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = 1.2;
      ctx.stroke();
    });

    // MicroDuck heading chevron
    ctx.save();
    ctx.translate(sx(kin.x), sy(kin.y));
    ctx.rotate(-kin.yaw);
    ctx.beginPath();
    ctx.moveTo(6.5, 0); ctx.lineTo(-4.8, -4.4); ctx.lineTo(-2.4, 0); ctx.lineTo(-4.8, 4.4);
    ctx.closePath();
    ctx.fillStyle = '#ff671f';
    ctx.fill();
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.restore();
  }
}
