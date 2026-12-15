import { clip } from './shared/util.js';

const DIRS = [[1, 0], [-1, 0], [0, 1], [0, -1]];
const keyOf = (r, c) => `${r},${c}`;

// maze grid & bfs routing

export class MazeGrid {
  constructor(layout, cellSize, wallHeight, startYaw = Math.PI * 0.5, maxWalls = 128) {
    Object.assign(this, { cellSize, wallHeight, startYaw, maxWalls });
    this.setLayout(layout);
  }

  setLayout(layout) {
    this.layout = layout.map(r => r.slice());
    this.rows = this.layout.length;
    this.cols = this.layout[0].length;
    this.rebuild();
  }

  rebuild() {
    const cs = this.cellSize, half = 0.5 * cs, halfH = 0.5 * this.wallHeight;
    this.wallList = [];
    this.freeList = [];
    this.start = [1, 1];
    this.dest = [this.rows - 2, this.cols - 2];

    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const v = this.layout[r][c];
        if (v === 1) {
          this.wallList.push({ r, c, inner: this.isInterior(r, c), pos: [r * cs, c * cs, halfH], size: [half, half, halfH] });
        } else {
          this.freeList.push({ r, c, xy: [r * cs, c * cs] });
          if (v === 'S') this.start = [r, c];
          else if (v === 'D') this.dest = [r, c];
        }
      }
    }
  }

  startXY() { return [this.start[0] * this.cellSize, this.start[1] * this.cellSize]; }
  destXY() { return [this.dest[0] * this.cellSize, this.dest[1] * this.cellSize]; }
  center() { return [0.5 * (this.rows - 1) * this.cellSize, 0.5 * (this.cols - 1) * this.cellSize]; }
  bounds() { const cs = this.cellSize; return [-0.5 * cs, (this.rows - 0.5) * cs, -0.5 * cs, (this.cols - 0.5) * cs]; }
  cellOf(x, y) { return [Math.round(x / this.cellSize), Math.round(y / this.cellSize)]; }
  inBounds(r, c) { return r >= 0 && r < this.rows && c >= 0 && c < this.cols; }
  isInterior(r, c) { return r > 0 && r < this.rows - 1 && c > 0 && c < this.cols - 1; }
  isCellFree(r, c) { return this.inBounds(r, c) && this.layout[r][c] !== 1; }

  isFreeWorld(x, y, margin = 0.06) {
    const [r, c] = this.cellOf(x, y);
    if (!this.isCellFree(r, c)) return false;
    const lim = 0.5 * this.cellSize + margin;

    for (let dr = -1; dr <= 1; dr++) {
      for (let dc = -1; dc <= 1; dc++) {
        const nr = r + dr, nc = c + dc;
        if (this.inBounds(nr, nc) && this.layout[nr][nc] === 1 &&
          Math.abs(x - nr * this.cellSize) < lim && Math.abs(y - nc * this.cellSize) < lim) {
          return false;
        }
      }
    }
    return true;
  }

  snapToFree(x, y) {
    let best = this.freeList[0], bestD = Infinity;
    for (const cell of this.freeList) {
      const d = Math.hypot(x - cell.xy[0], y - cell.xy[1]);
      if (d < bestD) { bestD = d; best = cell; }
    }
    const lim = 0.30 * this.cellSize;
    const sx = clip(x, best.xy[0] - lim, best.xy[0] + lim);
    const sy = clip(y, best.xy[1] - lim, best.xy[1] + lim);
    return this.isFreeWorld(sx, sy, 0.04) ? [sx, sy] : [best.xy[0], best.xy[1]];
  }

  segmentFree(ax, ay, bx, by) {
    const steps = Math.max(4, Math.ceil(Math.hypot(bx - ax, by - ay) / 0.04));
    for (let i = 1; i <= steps; i++) {
      const t = i / steps;
      if (!this.isFreeWorld(ax + (bx - ax) * t, ay + (by - ay) * t, 0.04)) return false;
    }
    return true;
  }

  bfsRoute(fromXY, toXY) {
    const goal = this.snapToFree(toXY[0], toXY[1]);
    if (this.segmentFree(fromXY[0], fromXY[1], goal[0], goal[1])) return [goal];

    let [sr, sc] = this.cellOf(fromXY[0], fromXY[1]);
    if (!this.isCellFree(sr, sc)) [sr, sc] = this.cellOf(...this.snapToFree(fromXY[0], fromXY[1]));
    const [gr, gc] = this.cellOf(goal[0], goal[1]);

    const q = [[sr, sc]];
    const prev = new Map([[keyOf(sr, sc), null]]);
    while (q.length) {
      const [r, c] = q.shift();
      if (r === gr && c === gc) break;
      for (const [dr, dc] of DIRS) {
        const nr = r + dr, nc = c + dc, k = keyOf(nr, nc);
        if (this.isCellFree(nr, nc) && !prev.has(k)) {
          prev.set(k, [r, c]);
          q.push([nr, nc]);
        }
      }
    }

    if (!prev.has(keyOf(gr, gc))) return null;
    const cells = [];
    for (let cur = [gr, gc]; cur; cur = prev.get(keyOf(cur[0], cur[1]))) cells.push(cur);
    cells.reverse();

    const route = [];
    for (let i = 1; i < cells.length - 1; i++) route.push([cells[i][0] * this.cellSize, cells[i][1] * this.cellSize]);
    route.push(goal);
    return route;
  }

  defaultTour() {
    return this.bfsRoute(this.startXY(), this.destXY()) || [this.destXY()];
  }

  canToggleWall(r, c, robotXY) {
    if (!this.isInterior(r, c)) return { ok: false, reason: 'outer border' };
    const isWall = this.layout[r][c] === 1;
    if (isWall) return { ok: true, isWall: true };

    const [rr, rc] = this.cellOf(robotXY[0], robotXY[1]);
    if (r === rr && c === rc) return { ok: false, isWall: false, reason: 'occupied by robot' };

    const lim = 0.5 * this.cellSize + 0.11;
    if (Math.abs(robotXY[0] - r * this.cellSize) < lim && Math.abs(robotXY[1] - c * this.cellSize) < lim) {
      return { ok: false, isWall: false, reason: 'too close to robot' };
    }
    if (this.wallList.length >= this.maxWalls) return { ok: false, isWall: false, reason: 'wall limit reached' };
    return { ok: true, isWall: false };
  }

  toggleWall(r, c, robotXY) {
    const check = this.canToggleWall(r, c, robotXY);
    if (!check.ok) return check;
    this.layout[r][c] = check.isWall ? 0 : 1;
    this.rebuild();
    return { ok: true, isWall: !check.isWall };
  }
}

// braided labyrinth generator

export function generateRandomMaze(rows = 9, cols = 9, braid = 0.16) {
  const R = rows | 1, C = cols | 1;
  const grid = Array.from({ length: R }, () => Array(C).fill(1));
  const stack = [[1, 1]];
  grid[1][1] = 0;

  while (stack.length) {
    const [r, c] = stack[stack.length - 1];
    const nbrs = [];
    for (const [dr, dc] of DIRS) {
      const nr = r + 2 * dr, nc = c + 2 * dc;
      if (nr > 0 && nr < R - 1 && nc > 0 && nc < C - 1 && grid[nr][nc] === 1) nbrs.push([nr, nc, r + dr, c + dc]);
    }
    if (!nbrs.length) { stack.pop(); continue; }
    const [nr, nc, wr, wc] = nbrs[Math.floor(Math.random() * nbrs.length)];
    grid[wr][wc] = grid[nr][nc] = 0;
    stack.push([nr, nc]);
  }

  for (let r = 1; r < R - 1; r++) {
    for (let c = 1; c < C - 1; c++) {
      if (grid[r][c] !== 1) continue;
      const h = grid[r][c - 1] === 0 && grid[r][c + 1] === 0 && grid[r - 1][c] === 1 && grid[r + 1][c] === 1;
      const v = grid[r - 1][c] === 0 && grid[r + 1][c] === 0 && grid[r][c - 1] === 1 && grid[r][c + 1] === 1;
      if ((h || v) && Math.random() < braid) grid[r][c] = 0;
    }
  }

  const farthest = (sr, sc) => {
    const dist = Array.from({ length: R }, () => Array(C).fill(-1));
    dist[sr][sc] = 0;
    const q = [[sr, sc]];
    let best = [sr, sc, 0];
    while (q.length) {
      const [r, c] = q.shift();
      if (dist[r][c] > best[2]) best = [r, c, dist[r][c]];
      for (const [dr, dc] of DIRS) {
        const nr = r + dr, nc = c + dc;
        if (nr > 0 && nr < R - 1 && nc > 0 && nc < C - 1 && grid[nr][nc] === 0 && dist[nr][nc] < 0) {
          dist[nr][nc] = dist[r][c] + 1;
          q.push([nr, nc]);
        }
      }
    }
    return best;
  };

  const [ar, ac] = farthest(1, 1);
  const [br, bc] = farthest(ar, ac);
  grid[ar][ac] = 'S';
  grid[br][bc] = 'D';

  let startYaw = 0;
  for (const [dr, dc] of DIRS) {
    if (grid[ar + dr]?.[ac + dc] === 0) { startYaw = Math.atan2(dc, dr); break; }
  }
  return { layout: grid, startYaw };
}
