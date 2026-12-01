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
print("pattern tests OK")
