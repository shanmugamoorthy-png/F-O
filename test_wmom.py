import numpy as np, pandas as pd
import wmom as W

def fake(seed, S=60, D=700, mom=0.0, split=None):
    rng = np.random.default_rng(seed)
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2023-01-02", periods=D)]
    drift = rng.normal(0, 0.0006, S)                     # persistent stock drift: momentum if mom > 0
    r = rng.normal(0, 0.012, (D, S)) + mom * drift[None, :] * 5
    C = 100 * np.exp(np.cumsum(r, 0))
    O = np.vstack([C[:1], C[:-1]]) * np.exp(rng.normal(0, 0.003, (D, S)))
    if split: C[split:, 0] /= 5; O[split:, 0] /= 5
    TV = np.full((D, S), 1e8) * rng.uniform(.8, 1.2, (D, S))
    return days, [f"S{i}" for i in range(S)], O, C, TV

def test_random_no_edge():
    w = W.weekly(*fake(1), W.LOOKBACKS["12 weeks"])
    assert len(w) > 100 and abs(W._t(w["long"] - w["short"])) < 3

def test_planted_momentum_found():
    w = W.weekly(*fake(2, mom=1.0), W.LOOKBACKS["12 weeks"])
    assert W._t(w["long"] - w["short"]) > 3

def test_no_lookahead():
    d, s, O, C, TV = fake(3, mom=1.0)
    a = W.weekly(d, s, O, C, TV, W.LOOKBACKS["4 weeks"])
    O2, C2 = O.copy(), C.copy(); O2[-10:] *= 1.3; C2[-10:] *= 1.3          # change the last two weeks only
    b = W.weekly(d, s, O2, C2, TV, W.LOOKBACKS["4 weeks"])
    k = a.week_start < d[-10]
    pd.testing.assert_frame_equal(a[k].reset_index(drop=True).drop(columns=["stocks"]), b[b.week_start < d[-10]].reset_index(drop=True).drop(columns=["stocks"]))

def test_split_dropped_and_report():
    d, s, O, C, TV = fake(4, split=300)
    w = W.weekly(d, s, O, C, TV, W.LOOKBACKS["12 weeks"])
    assert "S0" not in ",".join(w[(w.week_start > d[300]) & (w.week_start < d[300 + 70])].long_syms + w[(w.week_start > d[300]) & (w.week_start < d[300 + 70])].short_syms)
    r = W.report(d, s, O, C, TV)
    assert len(r["by_lookback"]) == 6 and len(r["summary"]) == 3

def test_prep():
    data = {f"S{i}": (["2024-01-01", "2024-01-02"], np.array([1., 2]), np.array([1., 2]), np.array([5., 5])) for i in range(3)}
    d, s, O, C, TV = W.prep(data)
    assert d == ["2024-01-01", "2024-01-02"] and C.shape == (2, 3)


def test_monthly():
    d, s, O, C, TV = fake(7, D=1100, mom=1.0)
    w = W.weekly(d, s, O, C, TV, W.LOOKBACKS_M["12 months, skip last month"], period="month")
    assert len(w) > 20 and W._t(w["long"] - w["short"]) > 2
    r = W.report(d, s, O, C, TV, lookback="12 months, skip last month", period="month")
    assert len(r["by_lookback"]) == 5 and "net cash bp" in r["summary"].columns
    d2, s2, O2, C2, TV2 = fake(8, D=1100)
    assert abs(W._t((lambda x: x["long"] - x["short"])(W.weekly(d2, s2, O2, C2, TV2, W.LOOKBACKS_M["12 months"], period="month")))) < 3
    # no look-ahead: changing prices after the last decision month must not change earlier rows
    O3, C3 = O.copy(), C.copy(); O3[-45:] *= 1.4; C3[-45:] *= 1.4
    w3 = W.weekly(d, s, O3, C3, TV, W.LOOKBACKS_M["12 months, skip last month"], period="month")
    k = w.week_start < d[-90]
    pd.testing.assert_frame_equal(w[k].reset_index(drop=True).drop(columns=["stocks"]), w3[w3.week_start < d[-90]].reset_index(drop=True).drop(columns=["stocks"]))
