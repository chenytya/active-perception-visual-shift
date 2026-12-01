"""R2 Phase 2, step 1: does the frozen methodology-v3 recognizer understand eye-in-hand robot images?

No model is trained or changed. The YCB mug (``025_mug``; not a methodology-v3 object) is
rendered at the six named views for 10 start orientations in two ways:

* ``protocol``: the dataset camera protocol (``IsaacYcbEnvironment``, object normalized to
  0.25 m, radius 4.0-5.4 x size from ``make_capture_setup``, empty scene), and
* ``robot``: the R2 eye-in-hand Franka camera (real-size mug on the pedestal table, radius
  3.0 x size, robot and table in view). The robot rotates the mug by ``-start_yaw`` instead of
  rotating the camera ring by ``+start_yaw``, which gives the same object-relative view.

Both use the dataset render settings (512 x 512, anti-aliasing off, auto-exposure off).
The frozen production recognizer (temperature-calibrated) then scores every image, and the
unseen mug objects of the v3 feature bank (policy_val + dev_test, Normal) give the
in-distribution reference.

    D:\\IsaacSim\\6.1.0\\python.bat scripts\\r2_recognizer_check.py render --output outputs\\r2_phase2\\recognizer_check
    python scripts/r2_recognizer_check.py evaluate --output outputs/r2_phase2/recognizer_check --publish-results docs/results/r2_phase2/recognizer_check
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

V3 = Path("D:/robot_rl/YCB_Camera_Demo/outputs/methodology_v3_formal_20261020")
INSTANCE_ID = "ycb_025_mug"
SEED = 20261007
STARTS = 10
VIEW_IDS = ("FRONT", "LEFT", "RIGHT", "TOP", "BACK", "CLOSER")
ROBOT_TOUR = ("FRONT", "LEFT", "TOP", "BACK", "RIGHT", "CLOSER")   # one short path through all views
CLASS_NAMES = ("mug", "bottle", "can", "bowl", "camera", "laptop")


def save_png(path: Path, rgb) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb)).save(path)


# --------------------------------------------------------------------------- render (Isaac Sim)

def render(args) -> None:
    from isaacsim import SimulationApp

    sys.argv = sys.argv[:1]   # Kit parses argv too; keep our options out of it
    app = SimulationApp({"headless": True, "anti_aliasing": 0})   # dataset render settings
    env = robot = None
    out = args.output
    rows = []
    try:
        import carb.settings

        carb.settings.get_settings().set("/rtx/post/histogram/enabled", False)
        from isaacsim.storage.native import get_assets_root_path, path_join

        from simulation.dataset_protocol import make_capture_setup
        from simulation.isaac_ycb_environment import IsaacYcbEnvironment
        from simulation.robot_arm.panda_env import PandaSixViewEnv, load_scene_config
        from simulation.robot_arm.robot_views import RobotViewEnvironment

        setups = [make_capture_setup(INSTANCE_ID, SEED, "iid_normal", start_index=i, start_count=STARTS) for i in range(STARTS)]
        config = load_scene_config()
        asset = path_join(get_assets_root_path(), config.mug_usd)

        # Dataset-protocol control.
        env = IsaacYcbEnvironment(app, asset, resolution=(512, 512), normalization_max_dimension_m=0.25,
                                  pose_euler_xyz_deg=tuple(config.mug_rotation_xyz_deg), tight_mesh_bounds=True)
        for i, setup in enumerate(setups):
            env.configure_capture(setup)
            for view in VIEW_IDS:
                name = f"protocol/start_{i:02d}_{view.lower()}.png"
                save_png(out / name, env.capture_view(view))
                rows.append({"set": "protocol", "start_index": i, "view_id": view, "image": name,
                             "start_yaw_deg": setup.start_yaw_degrees, "radius_scale": setup.radius_scale,
                             "camera_radius_m": env.radius})
            print(f"[protocol] start {i}: yaw {setup.start_yaw_degrees:.1f} deg, radius {env.radius:.3f} m", flush=True)
        env.close()
        env = None
        app.update()

        # Eye-in-hand robot images (same object-relative start orientations).
        config = replace(config, camera_resolution_hw=(512, 512))
        robot = RobotViewEnvironment(PandaSixViewEnv(app, config), config)
        robot.env.teleport(robot.q_views["FRONT"], settle_steps=120)
        robot.current_view_id = "FRONT"
        for i, setup in enumerate(setups):
            robot.phase = "reposition"
            ik = robot.set_mug_yaw(-setup.start_yaw_degrees)
            robot.phase = "capture"
            for view in ROBOT_TOUR:
                image = robot.capture_view(view)
                move = robot.moves[-1]
                error = robot.camera_pose_error(view)
                name = f"robot/start_{i:02d}_{view.lower()}.png"
                save_png(out / name, image)
                rows.append({"set": "robot", "start_index": i, "view_id": view, "image": name,
                             "start_yaw_deg": setup.start_yaw_degrees, "mug_yaw_deg": -setup.start_yaw_degrees,
                             "camera_radius_m": robot.radius, "camera_position_error_m": error[0],
                             "camera_orientation_error_deg": error[1], "move_success": move["success"],
                             "physx_contacts": move["physx_robot_scene_contacts"], "ik_source": ik[view]["source"]})
            print(f"[robot] start {i}: mug yaw {-setup.start_yaw_degrees:.1f} deg, max camera error "
                  f"{max(r['camera_position_error_m'] for r in rows if r['set'] == 'robot' and r['start_index'] == i) * 1000:.2f} mm",
                  flush=True)
        (out / "renders.json").write_text(json.dumps({"rows": rows, "robot_moves": robot.moves,
                                                      "robot_scene": robot.scene_parameters}, indent=2, default=float))
        print(f"RENDERED {len(rows)} images; robot moves {len(robot.moves)}, "
              f"failed moves {sum(not m['success'] for m in robot.moves)}", flush=True)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        for resource in (env, robot):
            try:
                if resource is not None:
                    resource.close()
            except BaseException:
                traceback.print_exc()
        app.close()


# --------------------------------------------------------------------------- evaluate (CPU python with torch)

def entropy(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    return float(-(p * np.log(p)).sum(axis=-1)) if p.ndim == 1 else -(p * np.log(p)).sum(axis=-1)


def evaluate(args) -> None:
    from PIL import Image

    from vision.inference import ResNet18Recognizer

    out = args.output
    renders = json.loads((out / "renders.json").read_text())
    recognizer = ResNet18Recognizer(V3 / "recognizer" / "best.pt", device="cpu", calibration_path=V3 / "recognizer" / "calibration.json")
    probabilities, embeddings = [], []
    for row in renders["rows"]:
        with Image.open(out / row["image"]) as image:
            result = recognizer.predict(np.asarray(image.convert("RGB")))
        probabilities.append(result.class_probabilities)
        embeddings.append(result.visual_embedding)
        row.update(p_mug=float(result.class_probabilities[0]), prediction=CLASS_NAMES[int(np.argmax(result.class_probabilities))],
                   correct=bool(np.argmax(result.class_probabilities) == 0), entropy=float(result.uncertainty))
    probabilities, embeddings = np.asarray(probabilities), np.asarray(embeddings)

    # In-distribution reference: unseen mug objects of the v3 bank (policy_val + dev_test, Normal light).
    groups = json.loads((V3 / "bank" / "groups.json").read_text())
    bank_p = np.load(V3 / "bank" / "probabilities.npy")
    bank_e = np.load(V3 / "bank" / "embeddings.npy")
    reference = [i for i, g in enumerate(groups) if g["class_name"] == "mug" and g["split"] in ("val", "test")
                 and g["condition"] == "iid_normal"]
    train = [i for i, g in enumerate(groups) if g["split"] == "train"]
    train_e = bank_e[train].reshape(-1, 512)
    train_n = train_e / np.linalg.norm(train_e, axis=1, keepdims=True)

    def nearest_train_cosine(vectors):
        v = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        return (v @ train_n.T).max(axis=1)

    ref_e = bank_e[reference].reshape(-1, 512)
    ref_nn = nearest_train_cosine(ref_e)
    nn = nearest_train_cosine(embeddings)
    for row, value in zip(renders["rows"], nn):
        row["nearest_train_cosine"] = float(value)

    summary_rows = []

    def add(label, view, p, nn_values):
        p = np.asarray(p)
        summary_rows.append({"set": label, "view_id": view, "images": len(p),
                             "accuracy_mug": float(np.mean(p.argmax(axis=1) == 0)),
                             "mean_p_mug": float(p[:, 0].mean()), "mean_entropy_nats": float(np.mean(entropy(p))),
                             "share_entropy_le_0.7": float(np.mean(entropy(p) <= 0.7)),
                             "mean_nearest_train_cosine": float(np.mean(nn_values)),
                             "top_wrong_class": (lambda wrong: CLASS_NAMES[np.bincount(wrong, minlength=6).argmax()] if len(wrong) else "")(
                                 p.argmax(axis=1)[p.argmax(axis=1) != 0])})

    for label in ("protocol", "robot"):
        index = [i for i, r in enumerate(renders["rows"]) if r["set"] == label]
        for view in VIEW_IDS:
            sel = [i for i in index if renders["rows"][i]["view_id"] == view]
            add(label, view, probabilities[sel], nn[sel])
        add(label, "ALL", probabilities[index], nn[index])
    for v, view in enumerate(VIEW_IDS):
        add("bank_unseen_mugs", view, bank_p[reference][:, v, :], nearest_train_cosine(bank_e[reference][:, v, :]))
    add("bank_unseen_mugs", "ALL", bank_p[reference].reshape(-1, 6), ref_nn)

    # Fused (mean) probabilities per start: FRONT only, FRONT+CLOSER, all six.
    fused_rows = []
    for label in ("protocol", "robot"):
        for subset_name, subset in (("FRONT", ("FRONT",)), ("FRONT+CLOSER", ("FRONT", "CLOSER")),
                                    ("FRONT+LEFT+TOP+BACK", ("FRONT", "LEFT", "TOP", "BACK")), ("all_six", VIEW_IDS)):
            correct, entropies = [], []
            for start in range(STARTS):
                sel = [i for i, r in enumerate(renders["rows"]) if r["set"] == label and r["start_index"] == start
                       and r["view_id"] in subset]
                fused = probabilities[sel].mean(axis=0)
                correct.append(fused.argmax() == 0)
                entropies.append(entropy(fused))
            fused_rows.append({"set": label, "views": subset_name, "starts": STARTS, "accuracy_mug": float(np.mean(correct)),
                               "mean_entropy_nats": float(np.mean(entropies))})
    for subset_name, subset in (("FRONT", (0,)), ("FRONT+CLOSER", (0, 5)), ("FRONT+LEFT+TOP+BACK", (0, 1, 3, 4)), ("all_six", range(6))):
        fused = bank_p[reference][:, list(subset), :].mean(axis=1)
        fused_rows.append({"set": "bank_unseen_mugs", "views": subset_name, "starts": len(reference),
                           "accuracy_mug": float(np.mean(fused.argmax(axis=1) == 0)), "mean_entropy_nats": float(np.mean(entropy(fused)))})

    # Paired robot-vs-protocol embedding similarity (same start and view).
    pairs = []
    for start in range(STARTS):
        for view in VIEW_IDS:
            a = [i for i, r in enumerate(renders["rows"]) if r["set"] == "protocol" and r["start_index"] == start and r["view_id"] == view]
            b = [i for i, r in enumerate(renders["rows"]) if r["set"] == "robot" and r["start_index"] == start and r["view_id"] == view]
            ea, eb = embeddings[a[0]], embeddings[b[0]]
            pairs.append(float(ea @ eb / np.linalg.norm(ea) / np.linalg.norm(eb)))

    report = {"recognizer": str(V3 / "recognizer" / "best.pt"), "temperature": recognizer.temperature,
              "instance": INSTANCE_ID, "starts": STARTS, "reference_groups": len(reference),
              "per_view": summary_rows, "fused": fused_rows,
              "paired_robot_protocol_embedding_cosine": {"mean": float(np.mean(pairs)), "min": float(np.min(pairs)),
                                                        "max": float(np.max(pairs))},
              "robot_render_checks": {"failed_moves": sum(not m["success"] for m in renders["robot_moves"]),
                                      "max_camera_position_error_m": max(r["camera_position_error_m"] for r in renders["rows"] if r["set"] == "robot"),
                                      "physx_contacts": sum(m["physx_robot_scene_contacts"] for m in renders["robot_moves"])}}
    (out / "recognizer_report.json").write_text(json.dumps(report, indent=2))
    import csv

    def write_csv(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows([{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()} for row in rows])

    write_csv(out / "per_view.csv", summary_rows)
    write_csv(out / "fused.csv", fused_rows)
    write_csv(out / "per_image.csv", [{k: r.get(k) for k in ("set", "start_index", "view_id", "start_yaw_deg", "prediction", "correct",
                                                              "p_mug", "entropy", "nearest_train_cosine", "image")} for r in renders["rows"]])
    for row in summary_rows:
        if row["view_id"] == "ALL":
            print(f"{row['set']:18s} per-view mug acc {row['accuracy_mug']:.3f}  p(mug) {row['mean_p_mug']:.3f}  "
                  f"entropy {row['mean_entropy_nats']:.3f}  NN-cos {row['mean_nearest_train_cosine']:.3f}  top wrong {row['top_wrong_class']}")
    for row in fused_rows:
        print(f"fused {row['set']:18s} {row['views']:22s} acc {row['accuracy_mug']:.3f} entropy {row['mean_entropy_nats']:.3f}")
    print("paired embedding cosine", report["paired_robot_protocol_embedding_cosine"])

    if args.publish_results:
        args.publish_results.mkdir(parents=True, exist_ok=True)
        for name in ("recognizer_report.json", "per_view.csv", "fused.csv", "per_image.csv"):
            shutil.copy(out / name, args.publish_results / name)
        sheet(out, args.publish_results / "robot_vs_protocol_start00.png")


def sheet(out: Path, path: Path, start: int = 0) -> None:
    from PIL import Image

    tiles = Image.new("RGB", (6 * 200 + 5 * 6, 2 * 200 + 6), (255, 255, 255))
    for r, label in enumerate(("protocol", "robot")):
        for c, view in enumerate(VIEW_IDS):
            with Image.open(out / label / f"start_{start:02d}_{view.lower()}.png") as image:
                tiles.paste(image.convert("RGB").resize((200, 200)), (c * 206, r * 206))
    tiles.save(path, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("render", "evaluate"))
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "r2_phase2" / "recognizer_check")
    parser.add_argument("--publish-results", type=Path, default=None)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    render(args) if args.stage == "render" else evaluate(args)


if __name__ == "__main__":
    main()
