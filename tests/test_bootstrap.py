import pytest
import torch

from spectralclip.eval.metrics import HeadTailSplit, holm, paired_bootstrap, verdict

SPLIT = HeadTailSplit(head=(0,), medium=(1, 2), tail=(3,))


def _data(n=400, c=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    targets = (torch.rand(n, c, generator=g) < 0.3).long()
    noise = torch.randn(n, c, generator=g)
    return targets, noise


def test_identical_runs_give_zero_interval():
    targets, noise = _data()
    res = paired_bootstrap(noise, noise.clone(), targets, SPLIT, n_boot=50)
    for r in res.values():
        assert r["delta"] == r["ci_lo"] == r["ci_hi"] == 0.0
        assert r["p"] == 1.0


@pytest.mark.parametrize("use_blocks", [False, True])
def test_informative_model_beats_random(use_blocks):
    targets, noise = _data()
    blocks = torch.arange(len(targets)) // 20 if use_blocks else None  # 20 tiles of 20 patches
    good = targets.float() + 0.5 * noise
    r = paired_bootstrap(noise, good, targets, SPLIT, n_boot=50, blocks=blocks)["macro"]
    assert r["delta"] > 0 and r["ci_lo"] > 0 and r["p"] < 0.05
    assert verdict(r["ci_lo"], r["ci_hi"]) == "better"


def test_seed_runs_are_averaged_per_metric():
    targets, noise = _data()
    good = targets.float() + 0.5 * noise
    one = paired_bootstrap(noise, good, targets, SPLIT, n_boot=5)["macro"]["delta"]
    two = paired_bootstrap([noise, noise], [good, good], targets, SPLIT, n_boot=5)["macro"]["delta"]
    assert two == pytest.approx(one)


def test_verdict_rules():
    assert verdict(0.001, 0.01) == "better"
    assert verdict(-0.01, -0.001) == "worse"
    assert verdict(-0.004, 0.01) == "non-inferior"
    assert verdict(-0.02, 0.01) == "inconclusive"


def test_holm_step_down():
    out = holm({"H1": 0.01, "H2": 0.04, "H3": 0.03})
    assert out["H1"]["p_adj"] == pytest.approx(0.03)
    assert out["H3"]["p_adj"] == pytest.approx(0.06)  # 2 * 0.03
    assert out["H2"]["p_adj"] == pytest.approx(0.06)  # max(0.06, 1 * 0.04): monotone
    assert [out[h]["reject"] for h in ("H1", "H2", "H3")] == [True, False, False]


def test_robustness_curve_flat_when_clouds_do_nothing():
    from spectralclip.eval.metrics import robustness_curve
    targets, noise = _data()
    good = targets.float() + 0.5 * noise
    res = robustness_curve({0.0: [good], 0.5: [good.clone()], 1.0: [good.clone()]}, targets, SPLIT, n_boot=20)
    assert all(abs(r[0] - 1) < 1e-9 for r in res["R"].values())
    assert abs(res["AURC"][0] - 1) < 1e-9


def test_robustness_curve_drops_when_signal_is_destroyed():
    from spectralclip.eval.metrics import robustness_curve
    targets, noise = _data()
    good = targets.float() + 0.5 * noise
    blocks = torch.arange(len(targets)) // 20
    res = robustness_curve({0.0: [good], 1.0: [noise]}, targets, SPLIT, n_boot=50, blocks=blocks)
    point, lo, hi = res["R"][1.0]
    assert hi < 1.0 and point < 1.0
    assert res["AURC"][0] == pytest.approx((1 + point) / 2)


def test_tail_minus_head_is_difference_of_deltas():
    targets, noise = _data()
    good = targets.float() + 0.5 * noise
    r = paired_bootstrap(noise, good, targets, SPLIT, n_boot=5)
    assert r["tail_minus_head"]["delta"] == pytest.approx(r["tail"]["delta"] - r["head"]["delta"])


def test_class_without_positives_is_left_out_of_macro():
    from spectralclip.eval.metrics import bucketed_map, mean_average_precision

    targets, noise = _data()
    targets[:, 3] = 0  # the tail class never occurs in this set
    r = mean_average_precision(noise, targets)
    assert torch.isnan(r.per_class[3])
    assert r.macro == pytest.approx(float(r.per_class[:3].mean()))
    assert bucketed_map(r.per_class, SPLIT)["head"] == pytest.approx(float(r.per_class[0]))
