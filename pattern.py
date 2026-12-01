"""Pattern finder: match a hand-drawn shape against the price history of every F&O stock. Pure numpy / pandas, no streamlit.

Data: closes of 5-minute bars, 75 per stock-day (as stored in the app's fnod table). A timeframe is made by keeping the close of every
m-th bar (m = 1, 3, 6, 12 bars = 5, 15, 30, 60 min; the daily close for "1 day").
Match score = correlation between the drawn curve and a price window after both are rescaled to the same height (so the size of the
move and the price level do not matter, only the shape). Research tool, not advice.
"""
import numpy as np
import pandas as pd

BARS_DAY = 75
TF_BARS = {"5 min": 1, "15 min": 3, "30 min": 6, "1 hour": 12, "1 day": 75}


def tf_index(tf):
    """Indexes (0..74) of the 5-min bars whose close ends each candle of this timeframe within a day."""
    m = TF_BARS[tf]
    if m >= BARS_DAY:
        return np.array([BARS_DAY - 1])
    idx = list(range(m - 1, BARS_DAY, m))
    if idx[-1] != BARS_DAY - 1:
        idx.append(BARS_DAY - 1)            # the short last candle of the day (15:15-15:30 for the hourly)
    return np.array(idx)


def fill_day(X):
    """Bars with no price (e.g. after 15:15 since the closing auction began, or a missed bar) take the last known price of that day,
    and a gap at the start of the day takes the first known one. Days with no price at all stay empty."""
    X = np.array(X, dtype="float64")
    X[~np.isfinite(X) | (X <= 0)] = np.nan
    n = X.shape[1]
    ok = np.isfinite(X)
    last = np.maximum.accumulate(np.where(ok, np.arange(n), -1), axis=1)
    rows = np.arange(X.shape[0])[:, None]
    out = np.where(last >= 0, X[rows, np.maximum(last, 0)], np.nan)
    first = np.where(ok.any(1), ok.argmax(1), 0)
    lead = np.isnan(out) & ok.any(1)[:, None]
    out[lead] = np.broadcast_to(X[np.arange(X.shape[0]), first][:, None], X.shape)[lead]
    return out


def to_tf(X, tf):
    """X = (days, 75) closes -> (values, day_no, bar_no), flat arrays in time order (bar_no = 5-min bar index that ends the candle)."""
    ix = tf_index(tf)
    v = fill_day(X)[:, ix]
    d = np.repeat(np.arange(X.shape[0]), len(ix))
    b = np.tile(ix, X.shape[0])
    return v.ravel(), d, b


def resample_curve(pts, n):
    """Drawn points [[x, y], ...] (x left->right, y up) -> n evenly spaced y values."""
    p = np.asarray(pts, dtype="float64")
    if p.ndim != 2 or len(p) < 2:
        return None
    p = p[np.argsort(p[:, 0], kind="stable")]
    xs, ys = p[:, 0], p[:, 1]
    if xs[-1] - xs[0] < 1e-9:
        return None
    return np.interp(np.linspace(xs[0], xs[-1], n), xs, ys)


def znorm(a, axis=-1):
    m = a.mean(axis=axis, keepdims=True)
    s = a.std(axis=axis, keepdims=True)
    return (a - m) / np.where(s < 1e-12, np.nan, s)


def best_windows(v, curve, W, last_only=False, lookback=None, min_amp=0.0):
    """Best-matching window of length W in one series. Returns (score, start, end_inclusive, move_pct) or None.
    last_only: only the window ending at the last bar. lookback: only windows ending within the last `lookback` bars."""
    n = len(v)
    if n < W:
        return None
    z = znorm(resample_curve_arr(curve, W))
    if np.isnan(z).any():
        return None
    first = 0
    if last_only:
        first = n - W
    elif lookback:
        first = max(0, n - lookback - W + 1)
    seg = v[first:]
    if len(seg) < W:
        return None
    win = np.lib.stride_tricks.sliding_window_view(seg, W)
    ok = np.isfinite(win).all(axis=1)
    if not ok.any():
        return None
    win = win[ok]
    starts = np.nonzero(ok)[0] + first
    amp = (win.max(1) - win.min(1)) / np.abs(win.mean(1)) * 100
    keep = amp >= min_amp
    if not keep.any():
        return None
    win, starts = win[keep], starts[keep]
    sc = (znorm(win) * z).mean(axis=1)
    k = int(np.nanargmax(sc))
    s = int(starts[k])
    move = (v[s + W - 1] / v[s] - 1) * 100
    return float(sc[k]), s, s + W - 1, float(move)


def resample_curve_arr(curve, W):
    c = np.asarray(curve, dtype="float64")
    return np.interp(np.linspace(0, len(c) - 1, W), np.arange(len(c)), c)


def scan(data, curve, tf="15 min", W=30, stretch=True, last_only=True, lookback=None, min_score=0.8, min_amp=0.5, top=20):
    """data = {sym: (days, X)} with X (ndays, 75) closes. curve = drawn y values (any length, y up).
    Returns a DataFrame (best match per stock) sorted by score: sym, score, W, start/end (day, bar), move %."""
    Ws = sorted({max(8, int(round(W * f))) for f in ((0.85, 1.0, 1.15) if stretch else (1.0,))})
    rows = []
    for sym, (days, X) in data.items():
        v, d, b = to_tf(X, tf)
        best = None
        for w in Ws:
            r = best_windows(v, curve, w, last_only, lookback, min_amp)
            if r and (best is None or r[0] > best[0][0]):
                best = (r, w)
        if best:
            (sc, s, e, mv), w = best
            if sc >= min_score:
                rows.append(dict(sym=sym, score=sc, W=w, d0=days[d[s]], b0=int(b[s]), d1=days[d[e]], b1=int(b[e]), move=mv,
                                 s=s, e=e))
    out = pd.DataFrame(rows, columns=["sym", "score", "W", "d0", "b0", "d1", "b1", "move", "s", "e"])
    return out.sort_values("score", ascending=False).head(top).reset_index(drop=True)


def bar_time(b):
    """Start time of 5-min bar number b as 'HH:MM'."""
    m = 9 * 60 + 15 + 5 * int(b)
    return f"{m // 60:02d}:{m % 60:02d}"


# ---- ready-made shapes (x 0..1, y up 0..1) to start from ----
def _smooth(xs, ys, n=60):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    return [[float(x), float(y)] for x, y in zip(np.linspace(xs[0], xs[-1], n), np.interp(np.linspace(xs[0], xs[-1], n), xs, ys))]


PRESETS = {
    "Double top": _smooth([0, .2, .35, .5, .65, .8, 1], [.15, .9, .5, .5, .9, .45, .1]),
    "Double bottom": _smooth([0, .2, .35, .5, .65, .8, 1], [.85, .1, .5, .5, .1, .55, .9]),
    "Head & shoulders": _smooth([0, .12, .25, .38, .5, .62, .75, .88, 1], [.1, .55, .35, .6, .95, .6, .35, .55, .1]),
    "Inverse H&S": _smooth([0, .12, .25, .38, .5, .62, .75, .88, 1], [.9, .45, .65, .4, .05, .4, .65, .45, .9]),
    "Cup (U)": _smooth([0, .15, .3, .5, .7, .85, 1], [.9, .55, .2, .1, .2, .55, .9]),
    "Triple bottom": _smooth([0, .1, .22, .34, .46, .58, .7, .82, 1], [.8, .1, .5, .1, .5, .1, .5, .7, .9]),
    "Ascending triangle": _smooth([0, .15, .3, .45, .6, .75, .9, 1], [.2, .9, .35, .9, .5, .9, .65, .9]),
    "Cup and handle": _smooth([0, .12, .25, .4, .55, .68, .78, .86, .93, 1], [.85, .6, .25, .1, .25, .6, .85, .72, .8, .98]),
    "Bull flag": _smooth([0, .3, .38, .5, .62, .75, .88, 1], [.05, .85, .8, .7, .74, .64, .68, .98]),
    "W with higher low": _smooth([0, .2, .38, .55, .75, .9, 1], [.85, .08, .55, .25, .7, .85, .98]),
    "Rounding bottom": _smooth([0, .15, .3, .45, .6, .75, .9, 1], [.9, .6, .35, .22, .25, .4, .65, .92]),
    "V recovery": _smooth([0, .3, .45, .5, .6, .8, 1], [.9, .6, .1, .05, .4, .75, .95]),
    "Base breakout": _smooth([0, .15, .3, .45, .6, .75, .85, 1], [.4, .5, .42, .52, .45, .5, .55, .95]),
    "Triple top": _smooth([0, .1, .22, .34, .46, .58, .7, .82, 1], [.2, .9, .5, .9, .5, .9, .5, .35, .1]),
    "Descending triangle": _smooth([0, .15, .3, .45, .6, .75, .9, 1], [.85, .15, .65, .15, .5, .15, .35, .05]),
    "Bear flag": _smooth([0, .3, .38, .5, .62, .75, .88, 1], [.95, .15, .2, .3, .26, .36, .32, .02]),
    "Falling wedge": _smooth([0, .12, .25, .4, .55, .7, .85, 1], [.95, .7, .85, .5, .65, .35, .45, .6]),
}


# ---------------- track record: what happened after past matches ----------------
MAX_BARS = 6000          # intraday timeframes: use only the latest bars of each stock (keeps the scan fast)


def window_scores(v, curve, W, min_amp=0.0):
    """Match score of every window of length W in series v: (starts, scores) for windows with all prices known and enough height."""
    n = len(v)
    if n < W:
        return np.array([], int), np.array([])
    z = znorm(resample_curve_arr(curve, W))
    if np.isnan(z).any():
        return np.array([], int), np.array([])
    win = np.lib.stride_tricks.sliding_window_view(v, W)
    ok = np.isfinite(win).all(axis=1)
    if not ok.any():
        return np.array([], int), np.array([])
    st = np.nonzero(ok)[0]
    win = win[ok]
    amp = (win.max(1) - win.min(1)) / np.abs(win.mean(1)) * 100
    keep = amp >= min_amp
    win, st = win[keep], st[keep]
    if len(st) == 0:
        return st, np.array([])
    return st, (znorm(win) * z).mean(axis=1)


def forward(v, e, h):
    """Return of the price h candles after candle e (in %); NaN when there is not enough data after e."""
    if e + h >= len(v) or not np.isfinite(v[e]) or not np.isfinite(v[e + h]) or v[e] <= 0:
        return np.nan
    return (v[e + h] / v[e] - 1) * 100


def track(data, curve, tf="1 day", W=60, stretch=True, min_score=0.85, min_amp=1.0, horizons=(5, 10, 20), up=True, max_move=60.0):
    """Every past match of the drawn shape (at most one per stock per pattern length, no overlapping matches) and what the price did
    over the next `horizons` candles. Nothing after the match is used to find it, so there is no look-ahead.
    Returns (events DataFrame, summary DataFrame). Summary compares with ALL windows of the same stocks (the ordinary drift)."""
    Ws = sorted({max(8, int(round(W * f))) for f in ((0.85, 1.0, 1.15) if stretch else (1.0,))})
    ev, base = [], {h: [] for h in horizons}
    for sym, (days, X) in data.items():
        v, d, b = to_tf(X, tf)
        off = 0
        if len(v) > MAX_BARS:
            off = len(v) - MAX_BARS
            v, d, b = v[off:], d[off:], b[off:]
        for h in horizons:                                    # ordinary drift: a start every ~5 candles, any shape
            r = np.array([forward(v, e, h) for e in range(0, len(v) - h, 5)])
            base[h].append(r[np.isfinite(r) & (np.abs(r) <= max_move)])
        found = []
        for w in Ws:
            st, sc = window_scores(v, curve, w, min_amp)
            for k in np.argsort(-sc):
                if sc[k] < min_score:
                    break
                e = int(st[k]) + w - 1
                if all(abs(e - e2) >= w for _, e2, _ in found):       # best first, no two matches overlap
                    found.append((float(sc[k]), e, w))
        for sc_, e, w in found:
            row = dict(sym=sym, day=days[d[e]], bar=int(b[e]), score=sc_, W=w)
            for h in horizons:
                row[f"r{h}"] = forward(v, e, h)
            ev.append(row)
    ev = pd.DataFrame(ev)
    sign = 1.0 if up else -1.0
    rows = []
    for h in horizons:
        bs = np.concatenate(base[h]) if base[h] else np.array([])
        bs = sign * bs
        if len(ev) and f"r{h}" in ev:
            x = sign * ev[f"r{h}"].to_numpy()
            x = x[np.isfinite(x) & (np.abs(x) <= max_move)]
        else:
            x = np.array([])
        n = len(x)
        t = (x.mean() - bs.mean()) / (x.std(ddof=1) / np.sqrt(n)) if n > 2 and x.std(ddof=1) > 0 and len(bs) else np.nan
        rows.append(dict(horizon=h, events=n, win=(x > 0).mean() * 100 if n else np.nan, avg=x.mean() if n else np.nan,
                         median=np.median(x) if n else np.nan, all_win=(bs > 0).mean() * 100 if len(bs) else np.nan,
                         all_avg=bs.mean() if len(bs) else np.nan, edge=(x.mean() - bs.mean()) if n and len(bs) else np.nan, t=t))
    return ev, pd.DataFrame(rows)
