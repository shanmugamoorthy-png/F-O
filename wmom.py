"""Weekly momentum backtest on F&O stocks. Rule (fixed, nothing fitted): on the last trading day of each week rank the stocks by their
past return over L weeks (optionally skipping the most recent week), buy the top N and short the bottom N at the NEXT week's first
open (the 09:20 price) and close both at that week's last close. Compared with the equal-weight average of all (liquid) F&O stocks.
Pure numpy / pandas. Research only, not advice."""
import numpy as np
import pandas as pd

LOOKBACKS = {"1 week": (1, 0), "4 weeks": (4, 0), "12 weeks": (12, 0), "26 weeks": (26, 0),
             "12 weeks, skip last week": (12, 1), "26 weeks, skip last week": (26, 1)}
COST_FUT, COST_CASH = 4.0, 25.0           # round-trip bp per leg per week (stock futures / cash delivery)
MAX_DAY_BP, MAX_WEEK_BP = 2500, 3000      # unadjusted splits / bonuses: a day over 25% or a week over 30% is dropped
LIQ_DAYS, MIN_STOCKS = 20, 30


def prep(data, min_share=0.5):
    """data = {sym: (days, open, close, traded_value)} (arrays, one value per stock-day) -> days, syms, O, C, TV (day x stock)."""
    syms = sorted(data)
    alld = sorted({d for v in data.values() for d in v[0]})
    ix = {d: i for i, d in enumerate(alld)}
    O, C, TV = (np.full((len(alld), len(syms)), np.nan) for _ in range(3))
    for j, s in enumerate(syms):
        d, o, c, t = data[s]
        k = np.array([ix[x] for x in d], int)
        O[k, j], C[k, j], TV[k, j] = o, c, t
    keep = np.isfinite(C).sum(1) >= min_share * max(len(syms), 1)
    return [d for d, k in zip(alld, keep) if k], syms, O[keep], C[keep], TV[keep]


def weeks_of(days):
    """[(first_idx, last_idx)] of every ISO week present."""
    iso = pd.Series(pd.to_datetime(days)).dt.isocalendar()
    key = (iso.year * 100 + iso.week).to_numpy()
    out, start = [], 0
    for i in range(1, len(days) + 1):
        if i == len(days) or key[i] != key[start]:
            out.append((start, i - 1)); start = i
    return out


def weekly(days, syms, O, C, TV, lookback, n=10, liq_top=0):
    """One row per week: long / short / market average return (bp) for the week after the decision day."""
    L, skip = lookback
    wk = weeks_of(days)
    dr = np.vstack([np.full((1, C.shape[1]), np.nan), C[1:] / C[:-1] - 1]) * 1e4
    bad = (np.abs(dr) > MAX_DAY_BP).astype(float)
    badc = np.cumsum(np.nan_to_num(bad), axis=0)
    tv = pd.DataFrame(TV).rolling(LIQ_DAYS, min_periods=LIQ_DAYS // 2).mean().shift(1).values   # liquidity from days before the decision day
    rows = []
    for w in range(L + skip, len(wk) - 1):
        d = wk[w][1]
        a, b = wk[w - L - skip][1], wk[w - skip][1]            # past window: close of week w-L-skip to close of week w-skip
        if (pd.Timestamp(days[wk[w + 1][0]]) - pd.Timestamp(days[d])).days > 6:
            continue                                            # a missing stretch of days
        mom = C[b] / C[a] - 1
        e, x = wk[w + 1]
        ret = (C[x] / O[e] - 1) * 1e4
        ok = np.isfinite(mom) & np.isfinite(ret) & (badc[d] - badc[a] == 0) & (np.abs(ret) <= MAX_WEEK_BP) & (badc[x] - badc[e - 1] == 0)
        if liq_top:
            t = tv[d]; fin = np.flatnonzero(np.isfinite(t))
            keep = np.zeros(len(t), bool); keep[fin[np.argsort(-t[fin])][:liq_top]] = True
            ok &= keep
        if ok.sum() < max(MIN_STOCKS, 4 * n):
            continue
        idx = np.flatnonzero(ok); order = idx[np.argsort(mom[idx])]
        rows.append({"decision": days[d], "week_start": days[e], "long": float(ret[order[-n:]].mean()), "short": float(ret[order[:n]].mean()),
                     "market": float(ret[idx].mean()), "stocks": int(ok.sum()),
                     "long_syms": ",".join(np.array(syms)[order[::-1][:n]]), "short_syms": ",".join(np.array(syms)[order[:n]])})
    return pd.DataFrame(rows)


def _t(x):
    x = pd.Series(x).dropna()
    sd = x.std(ddof=1) if len(x) > 2 else np.nan
    return round(x.mean() / (sd / np.sqrt(len(x))), 2) if sd and sd > 0 else np.nan


def summary(w, slip=0.0):
    """Rows: long top N, short bottom N (as a short position), long-short. avg = weekly bp, excess = vs the all-stock average."""
    if w.empty:
        return pd.DataFrame()
    legs = {"Long top N": (w["long"], w["long"] - w["market"], COST_FUT + slip),
            "Short bottom N": (-w["short"], w["market"] - w["short"], COST_FUT + slip),
            "Long-short (market neutral)": (w["long"] - w["short"], w["long"] - w["short"], 2 * (COST_FUT + slip))}
    out = []
    for k, (pnl, ex, cost) in legs.items():
        out.append({"position": k, "weeks": len(pnl), "up %": round((pnl > 0).mean() * 100, 1), "avg bp/week": round(pnl.mean(), 1),
                    "excess bp/week": round(ex.mean(), 1), "t (excess)": _t(ex), "net futures bp/week": round(pnl.mean() - cost, 1),
                    "net after cost, t": _t(pnl - cost)})
    return pd.DataFrame(out)


def report(days, syms, O, C, TV, n=10, liq_top=0, slip=0.0, lookback="12 weeks, skip last week"):
    w = weekly(days, syms, O, C, TV, LOOKBACKS[lookback], n, liq_top)
    out = {"weeks": w}
    if w.empty:
        return out
    out["summary"] = summary(w, slip)
    out["by_year"] = pd.DataFrame([{"year": y, **summary(g, slip).iloc[2].drop("position").to_dict()} for y, g in w.groupby(w.week_start.str[:4])])
    allr = []
    for k, lb in LOOKBACKS.items():
        wk = w if k == lookback else weekly(days, syms, O, C, TV, lb, n, liq_top)
        if not wk.empty:
            allr.append({"lookback": k, **summary(wk, slip).iloc[2].drop("position").to_dict()})
    out["by_lookback"] = pd.DataFrame(allr)
    return out
