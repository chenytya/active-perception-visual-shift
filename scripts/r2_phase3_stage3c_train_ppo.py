"""R2 Phase 3, stage 3C: the conditional Robot-Cost PPO-NoSTOP experiment (CPU, offline, no Isaac Sim).

    python scripts/r2_phase3_stage3c_train_ppo.py --reward original      # reproduction of the frozen checkpoint
    python scripts/r2_phase3_stage3c_train_ppo.py --reward robot_cost    # the one controlled reward change

Run only if ``experiment_manifest.json`` records the training gate as ``train``. One seed, the unchanged
methodology-v3 PPO-BC-NoSTOP recipe (``policy.train_ppo.train_ppo``; training bank, BC initialization,
normalization, network, optimizer settings, update budget, movement-only actions, training termination).
The only change of ``robot_cost`` is the movement term of the reward::

    original    r_t = [correct at termination] - 0.02 x normalized Euclidean camera travel
    robot_cost  r_t = [correct at termination] - beta_robot x planned seconds (training-object matrix)

``policy/train_ppo.py`` and ``simulation/offline_ppo_environment.py`` are not edited: the episode class and
the validation utility are replaced for this process only. Checkpoint selection uses policy_val with the
v3 key and utility = accuracy - beta_robot x seconds. The final test is never read.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from policy.actions import Action  # noqa: E402
from simulation.camera_views import VIEW_IDS  # noqa: E402
from simulation.offline_ppo_environment import PPOEpisode  # noqa: E402


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def matrix_from_manifest(manifest: dict) -> np.ndarray:
    """6 x 6 planned seconds (VIEW_IDS order), from the training-object matrix frozen in the manifest."""
    pairs = manifest["cost_matrix"]["pairs"]
    matrix = np.zeros((len(VIEW_IDS), len(VIEW_IDS)))
    for key, value in pairs.items():
        source, target = key.split(">")
        matrix[VIEW_IDS.index(source), VIEW_IDS.index(target)] = float(value["mean_s"])
    off = ~np.eye(len(VIEW_IDS), dtype=bool)
    if len(pairs) != 30 or not (matrix[off] > 0).all():
        raise SystemExit("The cost matrix must have all 30 directed pairs")
    return matrix


def calibrate_beta(bank, matrix: np.ndarray, original_weight: float) -> dict:
    """beta_robot such that the average directed move costs the same as under the original term."""
    off = ~np.eye(len(VIEW_IDS), dtype=bool)
    distances = []
    for index in range(len(bank.groups)):
        positions = np.asarray(bank.positions[index], dtype=np.float64)
        normalized = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=-1) / float(bank.radii[index])
        distances.append(normalized[off].mean())
    mean_normalized, mean_seconds = float(np.mean(distances)), float(matrix[off].mean())
    return {"beta_robot_per_s": original_weight * mean_normalized / mean_seconds, "mean_normalized_euclidean": mean_normalized,
            "mean_matrix_seconds": mean_seconds, "original_cost_weight": original_weight}


def robot_cost_episode(matrix: np.ndarray, beta: float):
    """``PPOEpisode`` whose movement penalty is beta x matrix seconds. Everything else is the parent's."""

    class RobotCostPPOEpisode(PPOEpisode):
        def step(self, action: Action):
            env = self._episode
            penalty = None
            if isinstance(action, Action) and action != Action.STOP and self._started and not self._done:
                source, target = env.visited[-1], VIEW_IDS.index(action.value)
                penalty = (self.cost_weight * env.action_cost(action, normalized=True), beta * float(matrix[source, target]))
            state, reward, done, info = super().step(action)
            if penalty is not None:
                reward = reward + penalty[0] - penalty[1]       # remove the Euclidean term, charge robot seconds
                info = dict(info, reward=reward)
            return state, reward, done, info

    return RobotCostPPOEpisode


def robot_seconds(record: dict, matrix: np.ndarray) -> float:
    views = [VIEW_IDS.index(t["view_id"]) for t in record["trace"]]
    return float(sum(matrix[a, b] for a, b in zip(views[:-1], views[1:])))


def training_minutes(log: Path) -> float | None:
    """Wall time between the INITIAL and COMPLETE lines of the training log (a finished run is not retrained)."""
    from datetime import datetime

    stamps = [datetime.strptime(line[:19], "%Y-%m-%d %H:%M:%S") for line in log.read_text(encoding="utf-8").splitlines()
              if " INITIAL " in line or " COMPLETE " in line]
    return (stamps[-1] - stamps[0]).total_seconds() / 60 if len(stamps) >= 2 else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reward", choices=("original", "robot_cost"), required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "r2_phase3_stage3c")
    parser.add_argument("--self-check", action="store_true", help="check the reward arithmetic on a few training scenes and exit (no training)")
    args = parser.parse_args()

    import torch

    import policy.train_ppo as T
    from evaluation.bc_report import summarize_episodes
    from policy.offline import OfflineEpisode, run_episode
    from policy.offline import ShiftProtocol as EpisodeProtocol     # the v3 protocol class (fusion, min_views)
    from policy.shift_bank import load_feature_bank

    S, base = load_script("r2_phase3_stage3c_cost_aware_selection"), load_script("r2_robot_baselines")
    cfg = S.load_config()
    budget = cfg["ppo_training_gate"]["training_budget"]
    seed = int(budget["seed"])
    manifest = json.loads(S.MANIFEST_FILE.read_text(encoding="utf-8"))
    if not args.self_check and manifest["ppo_training_gate"]["decision"] != "train":
        raise SystemExit("The training gate did not open: nothing is trained")
    source = base.V3 / "ppo" / "ppo_bc_nostop" / f"seed_{seed}"
    recipe = json.loads((source / "run_recipe.json").read_text(encoding="utf-8"))
    frozen = base.frozen_models()
    bank = load_feature_bank(base.V3 / "strict_bank")
    if bank.fingerprint != recipe["train"]["fingerprint"]:
        raise SystemExit("The training bank is not the one the frozen PPO checkpoint was trained on")
    if any(g["split"] == "final_test" for g in bank.groups):
        raise SystemExit("final_test groups present in the training bank")
    # The bank also holds the dev_test features; only its train and val (policy_val) parts are used here.
    train, val = bank.for_split("train"), bank.for_split("val")
    saved = torch.load(base.V3 / "normalization" / "policy_normalization.pt", map_location="cpu", weights_only=True)
    normalization = (saved["embedding_mean"], saved["embedding_std"])
    protocol, config = EpisodeProtocol(**recipe["protocol"]), dict(recipe["config"])
    matrix = matrix_from_manifest(manifest)
    calibration = calibrate_beta(train, matrix, float(config["cost_weight"]))
    beta = calibration["beta_robot_per_s"]
    Episode = robot_cost_episode(matrix, beta)

    if args.self_check:
        rng = np.random.default_rng(0)
        checked = 0
        for index in rng.integers(len(train.groups), size=20):
            a, b = PPOEpisode(train, int(index), protocol, config["cost_weight"]), Episode(train, int(index), protocol, config["cost_weight"])
            state, info = a.reset()
            b.reset()
            while not info["done"]:
                legal = np.flatnonzero(np.asarray(state.legal_action_mask)[:-1])
                action = T.ACTIONS[int(rng.choice(legal))]
                src = a._episode.visited[-1]
                euclid = a._episode.action_cost(action, normalized=True)
                state, ra, done, info = a.step(action)
                _, rb, _, _ = b.step(action)
                expected = ra + config["cost_weight"] * euclid - beta * matrix[src, VIEW_IDS.index(action.value)]
                assert abs(rb - expected) < 1e-12, (rb, expected)
                checked += 1
        print(json.dumps({"self_check_moves": checked, **calibration}, indent=1))
        return 0

    out = args.output / ("ppo_robot_cost" if args.reward == "robot_cost" else "ppo_original_reproduction") / f"seed_{seed}"
    identity = dict(recipe["identity"])
    if args.reward == "robot_cost":
        identity = {"stage": "r2_phase3_stage3c_ppo_robot_cost", "bank_fingerprint": bank.fingerprint, **calibration,
                    "cost_matrix_sha256": hashlib.sha256(json.dumps(manifest["cost_matrix"]["pairs"], sort_keys=True).encode()).hexdigest(),
                    "config_sha256": S.text_sha(S.CONFIG)}
        T.PPOEpisode = Episode

        def evaluate(model, eval_bank, eval_protocol, cost_weight, policy_seed, update):
            model.eval()
            records = [dict(run_episode(OfflineEpisode(eval_bank, i, eval_protocol), model), method="ppo", policy_seed=policy_seed, update=update)
                       for i in range(len(eval_bank.groups))]
            measured = summarize_episodes(records, eval_protocol.stop_threshold)[0]
            metrics = {k: measured[k] for k in ("accuracy", "macro_f1", "mean_views", "mean_cost_normalized")}
            metrics["wrong_policy_stop_count"] = sum(r["termination_reason"] == "policy_stop" and r["prediction"] != r["class_index"] for r in records)
            metrics["mean_robot_seconds"] = float(np.mean([robot_seconds(r, matrix) for r in records]))
            metrics["utility"] = metrics["accuracy"] - beta * metrics["mean_robot_seconds"]
            return metrics, records

        T._evaluate = evaluate
    result = T.train_ppo(train, val, frozen["bc_full"]["path"], out, seed=seed, protocol=protocol, config=config, identity=identity,
                         normalization=normalization)
    best = out / "best.pt"
    record = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "reward": args.reward, "seed": seed, "sha256": S.file_sha(best),
              "minutes": training_minutes(out / "training.log"), "config": config, "protocol": recipe["protocol"], "identity": identity,
              "bc_initialization_sha256": frozen["bc_full"]["sha256"], "train_groups": len(train.groups), "val_groups": len(val.groups),
              "summary": {k: v for k, v in result.items() if isinstance(v, (int, float, str, bool))} if isinstance(result, dict) else None}
    new, old = (torch.load(p, map_location="cpu", weights_only=False) for p in (best, frozen["ppo_bc_nostop"]["path"]))
    a, b = new["model_state_dict"], old["model_state_dict"]
    record["weights_bit_identical_to_frozen_ppo_bc_nostop"] = bool(a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a))
    record["selected_update"], record["frozen_ppo_bc_nostop_selected_update"] = new["update"], old["update"]
    (out / "frozen.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps({k: record[k] for k in ("reward", "sha256", "minutes", "weights_bit_identical_to_frozen_ppo_bc_nostop")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
