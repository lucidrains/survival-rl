import { fetchJSON, fetchBuffer } from './shared/util.js';
import { loadMuJoCo } from './shared/mujoco.js';
import { MicroDuckApartmentPolicies } from './sim/policy.js';
import { ApartmentView } from './scene.js';
import { ApartmentController } from './controller.js';

async function boot() {
  const stage = document.getElementById('duck-stage');
  const panel = document.getElementById('duck-panel');
  const status = document.getElementById('duck-status');
  const setStatus = (text) => { status.textContent = text; status.hidden = !text; };

  try {
    setStatus('Loading MuJoCo WASM, 3D MicroDuck & Stereo VisionSimba policy…');
    const [M, meta, polBuf] = await Promise.all([
      loadMuJoCo(),
      fetchJSON('assets/microduck/sim.json'),
      fetchBuffer('assets/policies/apartment_policies.bin.gz'),
    ]);

    const policies = new MicroDuckApartmentPolicies(polBuf);
    const [view, openFloorBuf] = await Promise.all([
      ApartmentView.create(stage, policies.vCfg),
      fetchBuffer(`assets/microduck/${meta.models.open_floor.file}`),
    ]);

    const badge = document.getElementById('policy-badge');
    if (badge && policies.header.source) {
      badge.textContent = policies.header.source;
      badge.hidden = false;
    }
    const vBadge = document.getElementById('vision-badge');
    if (vBadge && policies.vCfg) {
      const vc = policies.vCfg;
      vBadge.textContent = `2 Hz Stereo VisionSimba (${vc.views}×${vc.height}×${vc.width})`;
    }

    setStatus('');
    window.__apartment = new ApartmentController({
      view, panel, stage,
      assets: { M, meta, openFloorMjb: new Uint8Array(openFloorBuf), policies },
    });
  } catch (err) {
    console.error(err);
    setStatus(`Failed to load simulation: ${err.message}`);
  }
}

boot();
