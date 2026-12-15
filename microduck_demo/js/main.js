import { fetchJSON, fetchBuffer } from './shared/util.js';
import { loadMuJoCo } from './shared/mujoco.js';
import { MicroDuckPolicies } from './sim/policy.js';
import { MicroDuckView } from './scene.js';
import { MicroDuckController } from './controller.js';

async function boot() {
  const stage = document.getElementById('duck-stage');
  const panel = document.getElementById('duck-panel');
  const status = document.getElementById('duck-status');
  const setStatus = (text) => { status.textContent = text; status.hidden = !text; };

  try {
    setStatus('Loading MuJoCo WASM, 3D MicroDuck & policy…');
    const [M, meta, polBuf] = await Promise.all([
      loadMuJoCo(),
      fetchJSON('assets/microduck/sim.json'),
      fetchBuffer('assets/policies/microduck_policies.bin.gz'),
    ]);

    const models = {};
    const [view] = await Promise.all([
      MicroDuckView.create(stage, meta),
      ...Object.entries(meta.models).map(async ([k, v]) => {
        models[k] = new Uint8Array(await fetchBuffer(`assets/microduck/${v.file}`));
      }),
    ]);

    const policies = new MicroDuckPolicies(polBuf);
    const badge = document.getElementById('policy-badge');
    if (badge && policies.header.source) {
      badge.textContent = policies.header.source;
      badge.hidden = false;
    }

    setStatus('');
    window.__microduck = new MicroDuckController({ view, panel, stage, assets: { M, meta, models, policies } });
  } catch (err) {
    console.error(err);
    setStatus(`Failed to load simulation: ${err.message}`);
  }
}

boot();
