"""Offline tests for btst.py: python test_btst.py"""
import numpy as np
import pandas as pd
import btst as B


def fake(seed, S=80, D=500, reversal=0.0, split_day=None):
    """Vectors in btst order: [14:00, 15:15, 15:25, close, 09:20, 09:45, 10:15, 11:15, traded value]. The first half of the stocks are liquid (high value)."""
    rng = np.random.default_rng(seed)
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-01-01", periods=D)]
    data = {f"S{i}": {} for i in range(S)}
    last = {s: 100.0 for s in data}
    late_prev = {s: 0.0 for s in data}
    for k, day in enumerate(days):
        mg = rng.normal(0, 0.004)
        for i, s in enumerate(data):
            gap = mg + rng.normal(0, 0.008) - reversal * late_prev[s]
            o = last[s] * np.exp(gap)
            if split_day == k and s == "S0":
                o /= 5.0                                   # a 1:5 split: unadjusted price drops 80% overnight
            p14 = o * np.exp(rng.normal(0, .005))
            steps = rng.normal(0, 0.006, 3)                # 14:00->15:15, 15:15->15:25, 15:25->close
            p1515 = p14 * np.exp(steps[0]); p1525 = p1515 * np.exp(steps[1]); close = p1525 * np.exp(steps[2])
            late = float(steps.sum())
            tv = (1e9 if i < S // 2 else 1e7) * rng.uniform(0.8, 1.2)
            data[s][day] = np.array([p14, p1515, p1525, close, o, o * np.exp(rng.normal(0, .003)), o * np.exp(rng.normal(0, .004)),
                                     o * np.exp(rng.normal(0, .006)), tv, tv * 0.3 * rng.uniform(0.8, 1.2)])
            last[s], late_prev[s] = close, late
    return days, data


def test_random_has_no_edge():
    days, syms, X = B.build_panel(fake(1)[1])
    r = B.report(days, syms, X)
    row = r["by_n"].query("side == 'losers' and N == 5").iloc[0]
    print(r["by_n"].to_string(index=False))
    assert abs(row["t (excess)"]) < 3.0, row
    assert abs(row["excess bp"]) < 10


def test_planted_reversal_is_found():
    days, syms, X = B.build_panel(fake(2, reversal=0.3)[1])
    r = B.report(days, syms, X)
    lo = r["by_n"].query("side == 'losers' and N == 5").iloc[0]
    ga = r["by_n"].query("side == 'gainers' and N == 5").iloc[0]
    print("planted reversal:", lo["excess bp"], "bp losers,", ga["excess bp"], "bp gainers")
    assert lo["excess bp"] > 20 and lo["t (excess)"] > 5
    assert ga["excess bp"] < -20


def test_no_lookahead_in_selection():
    """Changing next-day prices must not change who is picked."""
    d = fake(3, D=60)[1]
    days, syms, X = B.build_panel(d)
    p1, _ = B.picks(days, syms, X)
    X2 = X.copy()
    X2[1:, :, 4:8] *= 1.02                                  # perturb every next-day bar except 14:00 / close columns
    p2, _ = B.picks(days, syms, X2)
    assert (p1[["day", "side", "rank", "sym"]].values == p2[["day", "side", "rank", "sym"]].values).all()


def test_split_and_missing_day_filters():
    days, syms, X = B.build_panel(fake(4, D=80, split_day=40)[1])
    p, _ = B.picks(days, syms, X)
    assert p["open (09:20)"].min() > -B.MAX_MOVE_BP, "a 1:5 split must not count as a gap"
    assert not ((p.sym == "S0") & (p.next_day == days[40])).any()
    X4 = np.delete(X, list(range(30, 36)), axis=0)           # a 6-trading-day hole in the data
    d4 = [x for i, x in enumerate(days) if not 30 <= i < 36]
    p4, _ = B.picks(d4, syms, X4)
    assert days[29] not in set(p4.day), "a long hole must not be bridged into one huge 'gap'"


def test_entry_time_and_liquidity():
    days, syms, X = B.build_panel(fake(5, reversal=0.3)[1])
    res = {e: B.report(days, syms, X, entry=e)["by_n"].query("side == 'losers' and N == 5").iloc[0]["excess bp"] for e in B.ENTRIES}
    print("excess by entry time:", {k: round(v, 1) for k, v in res.items()})
    assert res["15:30 (close)"] > res["15:15"] > 5, res           # later entry sees more of the late move, so it carries more of the reversal
    p, m = B.picks(days, syms, X, liq_top=40)
    assert len(p) > 0 and set(p.sym) <= {f"S{i}" for i in range(40)}, "liquidity filter kept an illiquid stock"
    p0, m0 = B.picks(days, syms, X, liq_top=0)
    assert len(m) == len(m0) or len(m) <= len(m0)


def test_liquidity_uses_only_past_days():
    days, syms, X = B.build_panel(fake(6, D=80)[1])
    p1, _ = B.picks(days, syms, X, liq_top=40)
    X2 = X.copy()
    X2[40:, :, B.TURN] = X2[40:, ::-1, B.TURN]             # shuffle traded value from day 40 on
    p2, _ = B.picks(days, syms, X2, liq_top=40)
    a, b2 = p1[p1.day < days[40]], p2[p2.day < days[40]]
    assert len(a) == len(b2) and (a.sym.values == b2.sym.values).all(), "liquidity ranking used same-day or future values"


if __name__ == "__main__":
    for t in (test_random_has_no_edge, test_planted_reversal_is_found, test_no_lookahead_in_selection, test_split_and_missing_day_filters,
              test_entry_time_and_liquidity, test_liquidity_uses_only_past_days):
        t()
        print("PASS", t.__name__)


def test_auction_regime_uses_1515_bar():
    rng = np.random.default_rng(5)
    S, D = 80, 12
    days = [str(d.date()) for d in pd.bdate_range("2026-07-27", periods=D)]
    data = {}
    for j in range(S):
        data[f"S{j}"] = {}
        for d in days:
            v = np.full(75, 100.0) * (1 + rng.normal(0, 0.003, 75)); vol = np.full(75, 1e4)
            if d >= B.CAS_START:
                v[72:] = np.nan                                  # no bars after 15:15 under the auction
            data[f"S{j}"][d] = B.extract(v, vol)
    dd, sy, X = B.build_panel(data)
    assert len(dd) == D                                          # post-auction days are not dropped
    r = B.report(dd, sy, X, entry="15:25")
    assert not r["picks"].empty and set(r["picks"].regime) == {"before auction", "auction (from 3 Aug 2026)"}
    assert "by_regime" in r and len(r["by_regime"]) == 2


def test_volume_spike_uses_past_only():
    rng = np.random.default_rng(9)
    S, D = 80, 40
    days = [str(d.date()) for d in pd.bdate_range("2026-03-02", periods=D)]
    data = {f"S{j}": {d: B.extract(100 * (1 + rng.normal(0, 0.003, 75)), rng.uniform(1e3, 2e3, 75)) for d in days} for j in range(S)}
    dd, sy, X = B.build_panel(data)
    r = B.report(dd, sy, X)
    p = r["picks"]; assert "vol_spike" in p and p.vol_spike.notna().sum() > 300 and abs(p.vol_spike.mean() - 1) < 0.1
    X2 = X.copy(); X2[-1, :, B.LATE] *= 50                     # change the last day only: earlier picks must not move
    p2 = B.report(dd, sy, X2)["picks"]
    k = p.day < dd[-2]
    assert np.allclose(p[k].vol_spike, p2[k].vol_spike, equal_nan=True)
