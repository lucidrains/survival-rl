import { canvas2d, isDark } from './shared/util.js';

export class Minimap {
  constructor(canvas) {
    this.canvas = canvas;
    this.view = { x0: 0, x1: 2.7, y0: 0, y1: 2.7, scale: 1, ox: 0, oy: 0 };
  }

  toWorld(px, py) {
    const v = this.view;
    return [v.x0 + (px - v.ox) / v.scale, v.y1 - (py - v.oy) / v.scale];
  }

  draw({ mode, maze, kin, trail, waypoints, activeIdx, editWalls = false }) {
    const { x: ctx, W, H } = canvas2d(this.canvas, this.canvas.clientWidth || 188, this.canvas.clientHeight || 188);
    const dark = isDark();
    ctx.clearRect(0, 0, W, H);

    let x0, x1, y0, y1;
    if (mode === 'maze' && maze) {
      [x0, x1, y0, y1] = maze.bounds();
    } else {
      let minX = kin.x - 1.5, maxX = kin.x + 1.5, minY = kin.y - 1.5, maxY = kin.y + 1.5;
      for (const [wx, wy] of waypoints) {
        minX = Math.min(minX, wx - 0.45); maxX = Math.max(maxX, wx + 0.45);
        minY = Math.min(minY, wy - 0.45); maxY = Math.max(maxY, wy + 0.45);
      }
      const half = 0.5 * Math.max(maxX - minX, maxY - minY);
      const cx = 0.5 * (minX + maxX), cy = 0.5 * (minY + maxY);
      [x0, x1, y0, y1] = [cx - half, cx + half, cy - half, cy + half];
    }

    const pad = 8;
    const scale = Math.min((W - 2 * pad) / (x1 - x0), (H - 2 * pad) / (y1 - y0));
    const ox = (W - (x1 - x0) * scale) * 0.5;
    const oy = (H - (y1 - y0) * scale) * 0.5;
    this.view = { x0, x1, y0, y1, scale, ox, oy };

    const sx = (wx) => ox + (wx - x0) * scale;
    const sy = (wy) => oy + (y1 - wy) * scale;
    const seg = (ax, ay, bx, by) => { ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke(); };

    ctx.fillStyle = dark ? '#202423' : '#f4f6f5';
    ctx.fillRect(0, 0, W, H);

    // grid & maze walls
    if (mode === 'maze' && maze) {
      const cs = maze.cellSize;
      ctx.strokeStyle = editWalls
        ? (dark ? 'rgba(92,208,184,0.22)' : 'rgba(17,145,126,0.22)')
        : (dark ? 'rgba(255,255,255,0.06)' : 'rgba(0,0,0,0.06)');
      ctx.lineWidth = 1;
      for (let i = 0; i <= maze.rows; i++) seg(sx((i - 0.5) * cs), sy(y0), sx((i - 0.5) * cs), sy(y1));
      for (let j = 0; j <= maze.cols; j++) seg(sx(x0), sy((j - 0.5) * cs), sx(x1), sy((j - 0.5) * cs));

      for (const [cell, col] of [[maze.start, 'rgba(34,197,94,0.18)'], [maze.dest, 'rgba(229,148,26,0.22)']]) {
        ctx.fillStyle = col;
        ctx.fillRect(sx((cell[0] - 0.5) * cs), sy((cell[1] + 0.5) * cs), cs * scale, cs * scale);
      }

      for (const w of maze.wallList) {
        ctx.fillStyle = w.inner ? (dark ? '#9c4e38' : '#c86448') : (dark ? '#735842' : '#c99668');
        ctx.fillRect(sx(w.pos[0] - w.size[0]) + 0.4, sy(w.pos[1] + w.size[1]) + 0.4, 2 * w.size[0] * scale - 0.8, 2 * w.size[1] * scale - 0.8);
      }
    } else {
      ctx.strokeStyle = dark ? 'rgba(255,255,255,0.08)' : 'rgba(0,0,0,0.08)';
      ctx.lineWidth = 1;
      for (let gx = Math.ceil(x0 / 0.5) * 0.5; gx <= x1; gx += 0.5) seg(sx(gx), 0, sx(gx), H);
      for (let gy = Math.ceil(y0 / 0.5) * 0.5; gy <= y1; gy += 0.5) seg(0, sy(gy), W, sy(gy));
    }

    // trail
    if (trail?.count > 1) {
      ctx.beginPath();
      for (let i = 0; i < trail.count; i++) {
        const px = sx(trail.pos[3 * i]), py = sy(trail.pos[3 * i + 1]);
        if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py);
      }
      ctx.strokeStyle = dark ? 'rgba(30,168,144,0.55)' : 'rgba(17,145,126,0.45)';
      ctx.lineWidth = 1.8;
      ctx.stroke();
    }

    // planned route
    if (activeIdx < waypoints.length) {
      ctx.beginPath();
      ctx.setLineDash([3, 3]);
      ctx.moveTo(sx(kin.x), sy(kin.y));
      for (let i = activeIdx; i < waypoints.length; i++) ctx.lineTo(sx(waypoints[i][0]), sy(waypoints[i][1]));
      ctx.strokeStyle = dark ? 'rgba(92,208,184,0.82)' : 'rgba(17,145,126,0.78)';
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // waypoints
    const dense = waypoints.length > 8;
    waypoints.forEach(([x, y], i) => {
      const wx = sx(x), wy = sy(y);
      const isDone = i < activeIdx, isActive = i === activeIdx, isFinal = i === waypoints.length - 1;
      const rad = isActive ? (dense ? 5.2 : 7) : isFinal ? (dense ? 5 : 6) : (dense ? 2.8 : 5);

      ctx.beginPath();
      ctx.arc(wx, wy, rad, 0, Math.PI * 2);
      ctx.fillStyle = isDone ? '#22c55e' : isActive ? '#11917e' : '#e5941a';
      ctx.fill();

      if (!dense || isActive || isFinal) {
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
      if (!dense && waypoints.length > 1) {
        ctx.fillStyle = '#fff';
        ctx.font = 'bold 8px ui-sans-serif, system-ui, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(String(i + 1), wx, wy + 0.4);
      }
    });

    // robot heading chevron
    ctx.save();
    ctx.translate(sx(kin.x), sy(kin.y));
    ctx.rotate(-kin.yaw);
    if (mode === 'maze' && maze?.rows >= 9) ctx.scale(0.8, 0.8);
    ctx.beginPath();
    ctx.moveTo(7.5, 0); ctx.lineTo(-5.5, -5); ctx.lineTo(-3, 0); ctx.lineTo(-5.5, 5);
    ctx.closePath();
    ctx.fillStyle = '#ff671f';
    ctx.fill();
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 1.3;
    ctx.stroke();
    ctx.restore();
  }
}
