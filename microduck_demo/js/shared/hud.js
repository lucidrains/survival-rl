import { el, canvas2d, clip } from './util.js';

const SPACE = '#8a8983';
const TEAL = '#11917e';

const ICONS = {
  click: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 3.5v2M4.6 5.6l1.4 1.4M3 10h2M13.4 5.6 12 7" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><path d="M9.2 9.2l10.3 4.1-4.4 1.6-1.6 4.4z" fill="currentColor" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/></svg>',
  drive: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="3" width="6" height="6" rx="1.5" fill="none" stroke="currentColor" stroke-width="1.7"/><rect x="2.5" y="12" width="6" height="6" rx="1.5" fill="none" stroke="currentColor" stroke-width="1.7"/><rect x="9" y="12" width="6" height="6" rx="1.5" fill="none" stroke="currentColor" stroke-width="1.7"/><rect x="15.5" y="12" width="6" height="6" rx="1.5" fill="none" stroke="currentColor" stroke-width="1.7"/><path d="M12 7.6V4.8M10.8 6l1.2-1.2L13.2 6" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/></svg>',
};

// Shared floating telemetry HUD (with live sparkline) & transient animated HintPill

export class Hud {
  constructor(stage) {
    this.primary = el('div');
    this.meter = el('i');
    this.state = el('div', { class: 'hud-state' });
    this.cmdLine = el('div');
    this.spark = el('canvas', { class: 'hud-spark' });
    this.legendA = el('span');
    this.legendB = el('span');

    const swatch = (color) => { const i = el('i'); i.style.background = color; return i; };
    this.host = el('div', { class: 'hud', hidden: true },
      el('div', { class: 'hud-box' }, this.primary, el('div', { class: 'hud-meter' }, this.meter), this.state),
      el('div', { class: 'hud-box' },
        this.cmdLine,
        this.spark,
        el('div', { class: 'hud-legend' },
          el('span', {}, swatch(SPACE), this.legendA),
          el('span', {}, swatch(TEAL), this.legendB),
        ),
      ),
    );
    stage.append(this.host);
  }

  update({ primaryHtml, meter, state, cmdText, hist, legendA, legendB }) {
    this.host.hidden = false;
    if (this.primary.innerHTML !== primaryHtml) this.primary.innerHTML = primaryHtml;
    this.meter.style.width = `${clip(100 * meter, 0, 100)}%`;
    if (this.state.textContent !== state) this.state.textContent = state;
    if (this.cmdLine.innerHTML !== cmdText) this.cmdLine.innerHTML = cmdText;
    if (this.legendA.textContent !== legendA) this.legendA.textContent = legendA;
    if (this.legendB.textContent !== legendB) this.legendB.textContent = legendB;
    this.drawSpark(hist);
  }

  drawSpark(hist) {
    const { x, W, H } = canvas2d(this.spark, 196, 44);
    x.clearRect(0, 0, W, H);
    if (!hist || hist.length < 2) return;

    const t0 = hist[0].t, t1 = Math.max(hist[hist.length - 1].t, t0 + 1);
    for (const [key, color, minTop] of [['a', SPACE, 0.2], ['b', TEAL, 0.16]]) {
      const top = hist.reduce((m, p) => Math.max(m, p[key]), minTop);
      x.beginPath();
      hist.forEach((p, i) => {
        const px = ((p.t - t0) / (t1 - t0)) * (W - 4) + 2;
        const py = Math.max(2, H - 3 - (Math.max(0, p[key]) / top) * (H - 8));
        if (i) x.lineTo(px, py); else x.moveTo(px, py);
      });
      x.strokeStyle = color;
      x.lineWidth = key === 'b' ? 2 : 1.5;
      x.stroke();
    }
  }
}

export class HintPill {
  constructor(stage, seconds = 8) {
    this.seconds = seconds;
    this.icon = el('span', { class: 'hint-icon' });
    this.text = el('span');
    this.el = el('div', { class: 'hint-pill gone', role: 'status', 'aria-live': 'polite' }, this.icon, this.text);
    stage.append(this.el);
    this.timer = 0;
  }

  show(text, icon = 'click') {
    this.text.textContent = text;
    this.icon.innerHTML = ICONS[icon] || ICONS.click;
    this.el.classList.remove('gone');
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.done(), this.seconds * 1000);
  }

  done() {
    clearTimeout(this.timer);
    this.timer = 0;
    this.el.classList.add('gone');
  }
}
