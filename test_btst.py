"""Offline tests for btst.py: python test_btst.py"""
import numpy as np
import pandas as pd
import btst as B


def fake(seed, S=60, D=500, reversal=0.0, split_day=None):
    rng = np.random.default_rng(seed)
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-01-01", periods=D)]
    data = {f"S{i}": {} for i in range(S)}
    last = {s: 100.0 for s in data}
    late_prev = {s: 0.0 for s in data}
    for k, day in enumerate(days):
        mg = rng.normal(0, 0.004)
        for s in data:
            gap = mg + rng.normal(0, 0.008) - reversal * late_prev[s]
            o = last[s] * np.exp(gap)
            if split_day == k and s == "S0":
                o /= 5.0                                   # a 1:5 split: unadjusted price drops 80% overnight
            c09, c0945, c1015, c1115 = o, o * np.exp(rng.normal(0, .003)), o * np.exp(rng.normal(0, .004)), o * np.exp(rng.normal(0, .006))
            p14 = o * np.exp(rng.normal(0, .005))
            late = rng.normal(0, 0.01)
            close = p14 * np.exp(late)
            # vector in BARS order: [14:00, close, 09:20, 09:45, 10:15, 11:15]
            data[s][day] = np.array([p14, close, c09, c0945, c1015, c1115])
            last[s], late_prev[s] = close, late
    return data


def test_random_has_no_edge():
    days, syms, X = B.build_panel(fake(1))
    r = B.report(days, syms, X)
    row = r["by_n"].query("side == 'losers' and N == 5").iloc[0]
    print(r["by_n"].to_string(index=False))
    assert abs(row["t (excess)"]) < 3.0, row
    assert abs(row["excess bp"]) < 10


def test_planted_reversal_is_found():
    days, syms, X = B.build_panel(fake(2, reversal=0.3))
    r = B.report(days, syms, X)
    lo = r["by_n"].query("side == 'losers' and N == 5").iloc[0]
    ga = r["by_n"].query("side == 'gainers' and N == 5").iloc[0]
    print("planted reversal:", lo["excess bp"], "bp losers,", ga["excess bp"], "bp gainers")
    assert lo["excess bp"] > 20 and lo["t (excess)"] > 5
    assert ga["excess bp"] < -20


def test_no_lookahead_in_selection():
    """Changing next-day prices must not change who is picked."""
    d = fake(3, D=60)
    days, syms, X = B.build_panel(d)
    p1, _ = B.picks(days, syms, X)
    X2 = X.copy()
    X2[1:, :, 2:] *= 1.02                                  # perturb every next-day bar except 14:00 / close columns
    p2, _ = B.picks(days, syms, X2)
    assert (p1[["day", "side", "rank", "sym"]].values == p2[["day", "side", "rank", "sym"]].values).all()


def test_split_and_missing_day_filters():
    days, syms, X = B.build_panel(fake(4, D=80, split_day=40))
    p, _ = B.picks(days, syms, X)
    assert p["open (09:20)"].min() > -B.MAX_MOVE_BP, "a 1:5 split must not count as a gap"
    assert not ((p.sym == "S0") & (p.next_day == days[40])).any()
    X4 = np.delete(X, list(range(30, 36)), axis=0)           # a 6-trading-day hole in the data
    d4 = [x for i, x in enumerate(days) if not 30 <= i < 36]
    p4, _ = B.picks(d4, syms, X4)
    assert days[29] not in set(p4.day), "a long hole must not be bridged into one huge 'gap'"


if __name__ == "__main__":
    for t in (test_random_has_no_edge, test_planted_reversal_is_found, test_no_lookahead_in_selection, test_split_and_missing_day_filters):
        t()
        print("PASS", t.__name__)
