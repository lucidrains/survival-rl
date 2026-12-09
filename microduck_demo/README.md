## MicroDuck demo

Browser-side MuJoCo WASM + Three.js frontend for policies trained with [`train_microduck_umaze.py`](../train_microduck_umaze.py).

### Usage

```bash
uv run microduck_demo/serve.py videos/microduck_umaze_e2e/microduck_umaze_e2e.pt
```

Or point at a run directory, explicit walker, or omit arguments for the bundled policy:

```bash
uv run microduck_demo/serve.py videos/microduck_umaze_e2e
uv run microduck_demo/serve.py --policy path/to/nav.pt --walker path/to/walker.pt
uv run microduck_demo/serve.py
```

Flags: `--port 8000`, `--host 127.0.0.1`, `--no-browser`, `--save`.

### Controls

- **Maze** (default: Grand Maze 11×11): click floor or minimap to navigate (`Shift+click` to queue), switch presets or generate random labyrinths, or toggle **Edit walls** to modify physics walls live.
- **Open floor**: 360° click-to-navigate and multi-waypoint presets.
- **Velocity**: direct 50 Hz walker control via sliders or `WASD` / arrow keys (`Space` to stop).

### Rebuilding assets (optional)

```bash
uv run --no-project microduck_demo/tools/export_demo.py \
  --walker videos/microduck_umaze_e2e/supermimic_cmd_walker.pt \
  --nav videos/microduck_umaze_e2e/microduck_umaze_e2e.pt \
  --meshopt <path/to/node_modules/meshoptimizer>
```
