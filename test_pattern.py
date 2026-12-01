"""Offline tests for pattern.py: python test_pattern.py"""
import numpy as np
import pattern as P

rng = np.random.default_rng(1)


def stock(shape=None, D=30):
    """30 days of random-walk closes; optionally paste a shape (list of y 0..1) into the last `len` 15-min bars."""
    X = 100 + np.cumsum(rng.normal(0, .05, (D, 75)).ravel()).reshape(D, 75)
    if shape is not None:
        v, d, b = P.to_tf(X, "15 min")
        sh = np.interp(np.linspace(0, 1, 30), np.linspace(0, 1, len(shape)), shape)
        base = v[-30]
        for i in range(30):
            X[d[-30 + i], b[-30 + i]] = base + sh[i] * 3
    return ([f"d{i}" for i in range(D)], X)


pts = P.PRESETS["Double top"]
curve = P.resample_curve(pts, 100)
assert len(curve) == 100
data = {f"S{i}": stock() for i in range(25)}
data["TOP"] = stock([p[1] for p in pts])
data["BOT"] = stock([p[1] for p in P.PRESETS["Double bottom"]])
r = P.scan(data, curve, "15 min", 30, True, True, None, -1.0, 0.0, 30)
assert r.sym.iloc[0] == "TOP", r.head()
assert r.score.iloc[0] > 0.9
rb = r.set_index("sym").score
assert rb["TOP"] > rb["BOT"] + 0.5
# history mode finds it too
r2 = P.scan(data, curve, "15 min", 30, True, False, 40, 0.9, 0.0, 5)
assert "TOP" in set(r2.sym)
# tf index sanity
assert list(P.tf_index("1 hour")) == [11, 23, 35, 47, 59, 71, 74]
assert list(P.tf_index("15 min"))[-1] == 74 and len(P.tf_index("15 min")) == 25
assert list(P.tf_index("1 day")) == [74]
# NaN windows are skipped, no crash
X = np.full((5, 75), np.nan)
assert P.scan({"N": (list("abcde"), X)}, curve, "5 min", 30, True, True, None, 0.0, 0.0, 5).empty
# the last 3 bars of every day missing (closing auction): daily candles must still work
X = 100 + np.cumsum(rng.normal(0, .05, (80, 75)).ravel()).reshape(80, 75)
X[:, 72:] = np.nan
X[5, :4] = np.nan
v, d, b = P.to_tf(X, "1 day")
assert np.isfinite(v).all() and len(v) == 80
assert P.fill_day(X)[5, 0] == X[5, 4]
r3 = P.scan({"A": ([f"d{i}" for i in range(80)], X)}, curve, "1 day", 30, True, False, 20, -1.0, 0.0, 5)
assert len(r3) == 1
print("pattern tests OK")

# ---- track record: a shape that is always followed by a +10% rise must show a clear edge; random data must not ----
def series_to_X(v):
    return np.repeat(np.asarray(v)[:, None], 75, axis=1)


pts = P.PRESETS["Double bottom"]
shape = np.array([p[1] for p in pts])
tr = {}
for i in range(6):
    v = 100 + np.cumsum(rng.normal(0, .3, 700))
    for loc in (80, 220, 380, 540):
        sh = np.interp(np.linspace(0, 1, 40), np.linspace(0, 1, len(shape)), shape)
        base = v[loc]
        v[loc:loc + 40] = base + sh * 6 + rng.normal(0, .05, 40)
        v[loc + 40:loc + 51] = v[loc + 39] * np.linspace(1.0, 1.10, 11)
        v[loc + 51:] += v[loc + 50] - v[loc + 51]
    tr[f"T{i}"] = ([f"d{k}" for k in range(700)], series_to_X(v))
ev, sm = P.track(tr, P.resample_curve(pts, 100), "1 day", 40, False, 0.95, 1.0, (5, 10, 20))
assert len(ev) >= 15, len(ev)
assert sm.loc[sm.horizon == 10, "win"].iloc[0] > 90 and sm.loc[sm.horizon == 10, "edge"].iloc[0] > 4, sm
rnd = {f"R{i}": ([f"d{k}" for k in range(700)], series_to_X(100 + np.cumsum(rng.normal(0, .3, 700)))) for i in range(8)}
ev2, sm2 = P.track(rnd, P.resample_curve(pts, 100), "1 day", 40, False, 0.9, 1.0, (5, 10, 20))
assert abs(sm2.edge.dropna()).max() < 4 if len(ev2) > 3 else True
print("track tests OK", len(ev), len(ev2))
