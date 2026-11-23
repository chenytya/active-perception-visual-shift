"""R1 Step 6: fusion module (policy/r1_fusion.py) and its hook into OfflineEpisode."""
from types import SimpleNamespace

import numpy as np
import pytest

from policy.actions import Action
from policy.offline import FixedSequencePolicy, OfflineEpisode, OraclePolicy, ShiftProtocol, fuse_probabilities, run_episode
from policy import r1_fusion as f
from simulation.camera_views import CameraViewPlanner, VIEW_IDS
from vision import reliability as rel

RNG = np.random.default_rng(0)


def _rows(k, rng=RNG, sharp=2.0):
    z = rng.normal(0, sharp, (k, 6))
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _by_view(rows, view_ids, features):
    """A reliability stand-in that depends only on what it is given (view identity)."""
    return np.array([1.0 + v for v in view_ids])


FUSERS = [f.MeanFuser(), f.GeoFuser(), f.ConfidenceFuser(2.0), f.ConfidenceFuser(2.0, "log"),
          f.ReliabilityFuser("quality_test", _by_view, gamma=1.5),
          f.ReliabilityFuser("quality_test_log", _by_view, gamma=1.5, pool="log")]


def _bank(groups=4, rng=None):
    rng = rng or np.random.default_rng(1)
    unit = np.array([CameraViewPlanner.view_position(v, (0, 0, 0), 2.0) for v in VIEW_IDS])
    meta = [dict(group_id=f"g{i}", instance_id=f"i{i}", class_index=i % 6, class_name=f"c{i % 6}", split="val",
                 condition="iid_normal", start_index=0, seed=0) for i in range(groups)]
    return SimpleNamespace(groups=meta, probabilities=np.stack([_rows(6, rng, 1.5) for _ in range(groups)]),
                           embeddings=rng.normal(0, 1, (groups, 6, 512)).astype(np.float32),
                           positions=np.tile(unit, (groups, 1, 1)), radii=np.full(groups, 2.0))


# ---------------------------------------------------------------- fusers
def test_mean_and_geo_are_bit_identical_to_the_v3_rule():
    rows = _rows(3)
    assert np.array_equal(f.MeanFuser().fuse(rows, (0, 2, 4)).fused_probs, fuse_probabilities(rows, "mean"))
    assert np.array_equal(f.GeoFuser().fuse(rows, (0, 2, 4)).fused_probs, fuse_probabilities(rows, "geo"))


def test_equal_weights_reduce_to_mean_and_geo_bit_for_bit():
    rows = _rows(4)
    mean, geo = fuse_probabilities(rows, "mean"), fuse_probabilities(rows, "geo")
    assert np.array_equal(f.ConfidenceFuser(0.0).fuse(rows, (0, 1, 2, 3)).fused_probs, mean)
    assert np.array_equal(f.ConfidenceFuser(0.0, "log").fuse(rows, (0, 1, 2, 3)).fused_probs, geo)
    assert np.array_equal(f.ReliabilityFuser("q", _by_view, gamma=0.0).fuse(rows, (0, 1, 2, 3)).fused_probs, mean)
    same = np.tile(rows[:1], (3, 1))
    assert np.array_equal(f.ConfidenceFuser(4.0).fuse(same, (0, 1, 2)).fused_probs, fuse_probabilities(same, "mean"))


@pytest.mark.parametrize("fuser", FUSERS, ids=lambda x: x.name)
def test_fusers_are_order_invariant(fuser):
    rows, views = _rows(4), (0, 1, 3, 5)
    order = [2, 0, 3, 1]
    a = fuser.fuse(rows, views)
    b = fuser.fuse(rows[order], tuple(views[i] for i in order))
    np.testing.assert_allclose(a.fused_probs, b.fused_probs, atol=1e-12)
    np.testing.assert_allclose(a.per_view_reliability[order], b.per_view_reliability, atol=1e-12)


@pytest.mark.parametrize("fuser", FUSERS, ids=lambda x: x.name)
def test_one_view_returns_its_own_posterior_and_outputs_are_normalized(fuser):
    row = _rows(1)
    state = fuser.fuse(row, (3,))
    np.testing.assert_allclose(state.fused_probs, row[0], atol=1e-12)
    assert state.uncertainty["mutual_information"] == 0.0 and state.uncertainty["disagreement"] == 0.0
    peaked = np.array([[1.0, 0, 0, 0, 0, 0], [0, 1.0, 0, 0, 0, 0], [0.5, 0.5, 0, 0, 0, 0]])
    out = fuser.fuse(peaked, (0, 1, 2)).fused_probs
    assert np.isfinite(out).all() and out.sum() == pytest.approx(1.0) and (out >= 0).all()


def test_confidence_weighting_favours_the_sharper_view():
    sharp, flat = np.array([0.9, 0.02, 0.02, 0.02, 0.02, 0.02]), np.array([0.1, 0.3, 0.15, 0.15, 0.15, 0.15])
    rows = np.stack([sharp, flat])
    state = f.ConfidenceFuser(4.0).fuse(rows, (0, 1))
    assert state.per_view_reliability[0] > state.per_view_reliability[1]
    assert state.per_view_reliability.sum() == pytest.approx(1.0)
    assert state.fused_probs[0] > fuse_probabilities(rows, "mean")[0]


def test_reliability_fuser_validates_scores_and_sharpens():
    rows = _rows(3)
    with pytest.raises(ValueError):
        f.ReliabilityFuser("bad", lambda r, v, x: np.array([1.0, 0.0, 1.0])).fuse(rows, (0, 1, 2))
    with pytest.raises(ValueError):
        f.ReliabilityFuser("bad", lambda r, v, x: np.ones(2)).fuse(rows, (0, 1, 2))
    soft = f.ReliabilityFuser("q", _by_view, gamma=1.0).fuse(rows, (0, 1, 5)).per_view_reliability
    hard = f.ReliabilityFuser("q", _by_view, gamma=4.0).fuse(rows, (0, 1, 5)).per_view_reliability
    np.testing.assert_allclose(soft, np.array([1, 2, 6]) / 9)
    assert hard[2] > soft[2]


def test_oracle_weight_uses_only_correct_views():
    rows = np.array([[0.7, 0.3, 0, 0, 0, 0], [0.2, 0.8, 0, 0, 0, 0], [0.6, 0.4, 0, 0, 0, 0]])
    state = f.OracleWeightFuser(label=0).fuse(rows, (0, 1, 2))
    np.testing.assert_allclose(state.fused_probs, rows[[0, 2]].mean(axis=0))
    np.testing.assert_allclose(state.per_view_reliability, [0.5, 0, 0.5])
    none_right = f.OracleWeightFuser(label=5).fuse(rows, (0, 1, 2))
    np.testing.assert_allclose(none_right.fused_probs, rows.mean(axis=0))


def test_evidence_state_uncertainties():
    rows = _rows(3)
    state = f.MeanFuser().fuse(rows, (0, 1, 2))
    assert state.view_ids == (0, 1, 2) and state.per_view_probs.shape == (3, 6)
    assert state.uncertainty["entropy"] == pytest.approx(float(rel.entropy(state.fused_probs)))
    assert state.uncertainty["mutual_information"] == pytest.approx(float(rel.mutual_information(rows)))
    assert state.uncertainty["disagreement"] == pytest.approx(float(rel.disagreement(rows, state.fused_probs)))


def test_invalid_inputs_are_refused():
    rows = _rows(2)
    with pytest.raises(ValueError):
        f.MeanFuser().fuse(rows, (0,))
    with pytest.raises(ValueError):
        f.MeanFuser().fuse(rows, (1, 1))
    with pytest.raises(ValueError):
        f.MeanFuser().fuse(rows * 2, (0, 1))
    with pytest.raises(ValueError):
        f.ConfidenceFuser(-1.0)
    with pytest.raises(ValueError):
        f.ConfidenceFuser(1.0, "max")


def test_make_fuser():
    assert f.make_fuser("mean").name == "mean" and f.make_fuser("geo").name == "geo"
    fuser = f.make_fuser("conf_log", beta=2.0)
    assert fuser.name == "conf_log" and fuser.beta == 2.0 and fuser.pool == "log"
    with pytest.raises(ValueError):
        f.make_fuser("quality_all")


# ---------------------------------------------------------------- OfflineEpisode hook
@pytest.mark.parametrize("rule, fuser", [("mean", f.MeanFuser()), ("geo", f.GeoFuser())])
def test_replay_with_the_matching_fuser_is_bit_identical(rule, fuser):
    bank = _bank()
    protocol = ShiftProtocol(stop_threshold=0.7, cost_weight=0.02, max_views=4, fusion=rule, min_views=2)
    for index in range(len(bank.groups)):
        reference = run_episode(OfflineEpisode(bank, index, protocol), FixedSequencePolicy())
        swapped = run_episode(OfflineEpisode(bank, index, protocol, fuser=fuser), FixedSequencePolicy())
        assert reference == swapped


def test_default_replay_has_no_evidence_and_fuser_replay_tracks_it():
    bank = _bank()
    protocol = ShiftProtocol(stop_threshold=0.0, cost_weight=0.02, max_views=4, fusion="mean", min_views=2)
    plain = OfflineEpisode(bank, 0, protocol)
    plain.reset()
    assert plain.evidence is None
    env = OfflineEpisode(bank, 0, protocol, fuser=f.ConfidenceFuser(2.0))
    env.reset()
    assert env.evidence.view_ids == (0,)
    env.peek(Action.TOP)
    assert env.evidence.view_ids == (0,)                     # peeking never changes the observed state
    env.step(Action.CLOSER)
    assert env.evidence.view_ids == (0, VIEW_IDS.index("CLOSER"))
    np.testing.assert_array_equal(env.output.class_probabilities, env.evidence.fused_probs)
    assert np.isfinite(OraclePolicy(env).action_scores()[:-1]).any()


def test_fused_replay_never_reads_unobserved_views():
    bank = _bank()
    protocol = ShiftProtocol(stop_threshold=0.0, cost_weight=0.02, max_views=4, fusion="mean", min_views=2)
    seen = [VIEW_IDS.index(v) for v in ("FRONT", "CLOSER", "TOP")]
    blind = SimpleNamespace(**vars(bank))
    blind.probabilities, blind.embeddings = bank.probabilities.copy(), bank.embeddings.copy()
    hidden = [i for i in range(6) if i not in seen]
    blind.probabilities[:, hidden] = np.nan
    blind.embeddings[:, hidden] = np.nan
    for fuser in FUSERS:
        outputs = []
        for source in (bank, blind):
            env = OfflineEpisode(source, 1, protocol, fuser=fuser)
            env.reset()
            env.step(Action.CLOSER)
            env.step(Action.TOP)
            outputs.append(env.evidence)
        np.testing.assert_array_equal(outputs[0].fused_probs, outputs[1].fused_probs)
        np.testing.assert_array_equal(outputs[0].per_view_reliability, outputs[1].per_view_reliability)


def test_features_are_aligned_and_passed_to_the_fuser():
    bank = _bank()
    protocol = ShiftProtocol(stop_threshold=0.0, cost_weight=0.02, max_views=4, fusion="mean", min_views=2)
    quality = np.arange(len(bank.groups) * 6, dtype=float).reshape(len(bank.groups), 6, 1) + 1.0
    received = []

    def from_features(rows, view_ids, features):
        received.append(features.copy())
        return features[:, 0]

    env = OfflineEpisode(bank, 2, protocol, fuser=f.ReliabilityFuser("q", from_features), features=quality)
    env.reset()
    env.step(Action.BACK)
    np.testing.assert_array_equal(received[-1][:, 0], quality[2, [0, VIEW_IDS.index("BACK")], 0])
    default = OfflineEpisode(bank, 2, protocol, fuser=f.ReliabilityFuser("q", lambda r, v, x: np.full(len(r), x.shape[1])))
    default.reset()                                               # embeddings by default: 512 features
    with pytest.raises(ValueError):
        OfflineEpisode(bank, 2, protocol, fuser=f.MeanFuser(), features=np.zeros((2, 6, 1)))
