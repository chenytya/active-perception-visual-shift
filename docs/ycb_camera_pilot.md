# YCB camera pilot

This pilot checks that one movable Isaac Sim RGB camera can render and save a short, repeatable episode. It uses the YCB `025_mug` asset, starts at `FRONT`, then captures `LEFT`, `TOP`, and `CLOSER`. The result is four 256 × 256 RGB views, including the initial view.

Run from the repository root with Isaac Sim 6.1.0 installed at the path below:

```powershell
D:\IsaacSim\6.1.0\python.bat scripts\run_ycb_pilot.py
```

Use `--output-dir PATH` to choose another destination. By default, the script writes four PNG images and `capture.json` to `outputs/ycb_camera_pilot/`. The JSON records the resolved YCB asset URI, action, viewpoint, camera position, and image shape for every frame. Isaac Sim resolves the asset from its configured asset root, which may be a remote service or a local asset pack; the first load may take extra time.

Choose up to three movement actions with `--actions`. To inspect the right side and back in another four-view episode:

```powershell
D:\IsaacSim\6.1.0\python.bat scripts\run_ycb_pilot.py --actions RIGHT BACK TOP --output-dir outputs\ycb_right_back
```

`RIGHT` and `BACK` are available camera poses even though the default episode does not visit them. `STOP` is an action handled by the recognition controller: it ends the episode without moving the camera or producing another image. This capture-only script visits the requested poses; it does not run the recognizer or policy stopping logic.

Inspect the four PNGs to confirm the mug remains visible from each pose and whether its handle becomes visible. The script uses a separate headless Isaac Sim process; it does not operate on the stage already open in the GUI.

This is a camera and rendering pilot, **not** the formal unseen-instance dataset in Issue #1. One YCB model does not supply independent training, validation, and test instances or the planned low-light and occlusion conditions. The existing instance manifests remain empty until separate 3D assets and splits are chosen.
