"""BTST backtest: F&O stocks that fall the most in the last 1.5 hours of the day (14:00 -> entry time).
Buy at the entry time (15:15, 15:25 or the 15:30 close), sell the next trading day. Measures the next-day gap (price at 09:20, the
first 5-minute close) and a few later exit times, against the average of all (liquid) F&O stocks that day.
Pure numpy / pandas, no streamlit.

Data per stock-day: closes of 5-minute bars (75 per day; bar k closes at 09:20 + 5k minutes) and the day's traded value, as stored
in the app's fnod / fnov tables. Research only, not advice.
"""
import numpy as np
import pandas as pd

BARS = [56, 71, 73, 74, 0, 5, 11, 23]      # bar indexes kept: 14:00, 15:15, 15:25, 15:30 close, 09:20, 09:45, 10:15, 11:15
C1400, TURN = 0, len(BARS)
LATE = len(BARS) + 1                        # extra column: traded value 14:05-15:15 (bars 57..71), for the volume-spike test
NCOL = len(BARS) + 2                  # column of the 14:00 price; last column = the day's traded value (price x volume)
ENTRIES = {"15:15": 1, "15:25": 2, "15:30 (close)": 3}
EXITS = {"open (09:20)": 4, "09:45": 5, "10:15": 6, "11:15": 7, "next close": 3}
COST_DELIVERY, COST_FUTURES = 25.0, 4.0     # round-trip bp: BTST in cash (STT both sides, stamp, DP) / in stock futures
MAX_MOVE_BP = 2500                          # overnight moves beyond 25% are splits / bonuses in unadjusted data: dropped
MIN_STOCKS = 30                             # a day needs at least this many valid stocks
CAS_START = "2026-08-03"                    # SEBI closing auction session: F&O stocks stop continuous trading at 15:15 from this day
LAST_CONT = 1                               # column of the 15:15 bar = last continuous-trading price on and after CAS_START
LIQ_DAYS = 20                               # liquidity = average traded value of the previous 20 days (never the same day)


def extract(close75, vol75=None):
    """Kept bars (+ traded value) of one stock-day. close75 / vol75 = 75 floats, NaN where missing."""
    c = np.asarray(close75, dtype="float64")
    out = np.full(NCOL, np.nan)
    if len(c) < 75:
        return out
    out[:len(BARS)] = c[BARS]
    if vol75 is not None and len(vol75) >= 75:
        v = np.asarray(vol75, dtype="float64")[:75]
        m = np.isfinite(c[:75]) & np.isfinite(v)
        if m.sum() >= 60:
            out[TURN] = float((c[:75][m] * v[m]).sum())
        w = np.zeros(75, bool); w[57:72] = True
        mw = m & w
        if mw.sum() >= 12:
            out[LATE] = float((c[:75][mw] * v[mw]).sum())
    return out


def col(day, c):
    """Column to read on `day`: from CAS_START the 15:25 / 15:30 bars no longer exist as normal trading, so they become the 15:15 bar."""
    return LAST_CONT if (c in (ENTRIES["15:25"], ENTRIES["15:30 (close)"]) and day >= CAS_START) else c


def build_panel(data, min_share=0.5):
    """data = {sym: {day: vector from extract()}} -> (days, syms, X[day, sym, column]). Thin days (holidays, half downloads) are dropped."""
    syms = sorted(data)
    alld = sorted({d for v in data.values() for d in v})
    cnt = {d: sum(1 for s in syms if d in data[s] and np.isfinite(data[s][d][LAST_CONT])) for d in alld}
    days = [d for d in alld if cnt[d] >= min_share * max(len(syms), 1)]
    ix = {d: i for i, d in enumerate(days)}
    X = np.full((len(days), len(syms), NCOL), np.nan)
    for j, s in enumerate(syms):
        for d, v in data[s].items():
            if d in ix:
                X[ix[d], j] = v
    return days, syms, X


def picks(days, syms, X, max_n=10, min_drop_bp=0.0, entry="15:30 (close)", liq_top=0):
    """Every day's worst and best `max_n` stocks (14:00 -> entry time) with their next-day results.
    liq_top > 0 keeps only the most liquid stocks (by the previous 20 days' traded value). Returns (picks, market): picks has one
    row per stock-day (side, rank, drop_bp, entry price, mkt_open = that day's all-stock average gap, one column per exit in bp);
    market has the all-stock average per day and exit, over the same (liquid) stocks."""
    ec = ENTRIES[entry]
    rows, mk = [], []
    sy = np.array(syms)
    late = pd.DataFrame(X[:, :, LATE])
    spike = (late / late.rolling(LIQ_DAYS, min_periods=LIQ_DAYS // 2).mean().shift(1)).values   # today's late volume vs the previous 20 days' (same window)
    tv = pd.DataFrame(X[:, :, TURN]).rolling(LIQ_DAYS, min_periods=LIQ_DAYS // 2).mean().shift(1).values   # uses days before d only
    for d in range(len(days) - 1):
        if (pd.Timestamp(days[d + 1]) - pd.Timestamp(days[d])).days > 4:      # a missing day in between: the gap would be too long
            continue
        ecd = col(days[d], ec)
        px = X[d, :, ecd]
        r = (px / X[d, :, C1400] - 1) * 1e4
        ex = {k: (X[d + 1, :, col(days[d + 1], c)] / px - 1) * 1e4 for k, c in EXITS.items()}
        ok = np.isfinite(r) & np.isfinite(px) & (px > 0)
        for v in ex.values():
            ok &= np.isfinite(v)
        ok &= np.abs(ex["open (09:20)"]) <= MAX_MOVE_BP
        if liq_top:
            t = tv[d]
            fin = np.flatnonzero(np.isfinite(t))
            keep = np.zeros(len(t), bool)
            keep[fin[np.argsort(-t[fin])][:liq_top]] = True
            ok &= keep
        if ok.sum() < MIN_STOCKS:
            continue
        mrow = {k: float(v[ok].mean()) for k, v in ex.items()}
        mk.append({"day": days[d], **mrow})
        idx = np.flatnonzero(ok)
        order = idx[np.argsort(r[idx])]
        for side, sel in (("losers", order[:max_n]), ("gainers", order[::-1][:max_n])):
            for rk, j in enumerate(sel, 1):
                if (side == "losers" and r[j] > -min_drop_bp) or (side == "gainers" and r[j] < min_drop_bp):
                    continue
                rows.append({"day": days[d], "next_day": days[d + 1], "side": side, "rank": rk, "sym": sy[j], "drop_bp": float(r[j]),
                             "regime": "auction (from 3 Aug 2026)" if days[d] >= CAS_START else "before auction", "vol_spike": float(spike[d, j]), "entry": float(px[j]), "mkt_open": mrow["open (09:20)"], **{k: float(v[j]) for k, v in ex.items()}})
    return pd.DataFrame(rows), pd.DataFrame(mk).set_index("day") if mk else pd.DataFrame()


def stat(p, mkt, exit_name="open (09:20)", slip_bp=0.0):
    """Results of one set of picks at one exit time. Excess = the picks' daily average minus the all-stock average that day.
    slip_bp = extra round-trip slippage on top of the cost model."""
    if p.empty:
        return {}
    g = p[exit_name]
    daily = p.groupby("day")[exit_name].mean()
    m = mkt[exit_name].reindex(daily.index)
    ex = daily - m
    sd = ex.std(ddof=1) if len(ex) > 2 else np.nan
    return {"days": len(daily), "picks": len(p), "up %": round((g > 0).mean() * 100, 1), "avg bp": round(g.mean(), 1),
            "market bp": round(m.mean(), 1), "excess bp": round(ex.mean(), 1),
            "t (excess)": round(ex.mean() / (sd / np.sqrt(len(ex))), 2) if sd and sd > 0 else np.nan,
            "net cash bp": round(g.mean() - COST_DELIVERY - slip_bp, 1), "net futures bp": round(g.mean() - COST_FUTURES - slip_bp, 1)}


def report(days, syms, X, ns=(1, 3, 5, 10), min_drop_bp=0.0, entry="15:30 (close)", liq_top=0, slip_bp=0.0):
    """All tables of the tab. `by_n`: losers and gainers for each N at the open; `by_exit`: worst-5 losers at each exit time;
    `by_year`: worst-5 losers at the open; `by_drop`: worst-5 losers split by how far they fell."""
    p, mkt = picks(days, syms, X, max(ns), min_drop_bp, entry, liq_top)
    out = {"picks": p, "market": mkt}
    if p.empty:
        return out
    out["by_n"] = pd.DataFrame([{"side": s, "N": n, **stat(p[(p.side == s) & (p["rank"] <= n)], mkt, slip_bp=slip_bp)}
                                for s in ("losers", "gainers") for n in ns])
    l5 = p[(p.side == "losers") & (p["rank"] <= 5)]
    out["by_exit"] = pd.DataFrame([{"exit": k, **stat(l5, mkt, k, slip_bp)} for k in EXITS])
    out["by_year"] = pd.DataFrame([{"year": y, **stat(g, mkt, slip_bp=slip_bp)} for y, g in l5.groupby(l5.day.str[:4])])
    out["by_regime"] = pd.DataFrame([{"period": k, **stat(g, mkt, slip_bp=slip_bp)} for k, g in l5.groupby("regime")])
    sp = l5.dropna(subset=["vol_spike"])
    if len(sp) >= 40:
        b = pd.cut(sp.vol_spike, [0, 1, 2, 1e9], labels=["normal volume (<1x)", "1-2x usual", "spike (2x+)"])
        out["by_spike"] = pd.DataFrame([{"late volume vs usual": k, "avg x": round(g.vol_spike.mean(), 2), **stat(g, mkt, slip_bp=slip_bp)}
                                        for k, g in sp.groupby(b, observed=True) if len(g) >= 20])
    if len(l5) >= 40:
        q = pd.qcut(l5.drop_bp, 4, labels=["fell most", "2nd", "3rd", "fell least"])
        out["by_drop"] = pd.DataFrame([{"fall in last 1.5h": k, "avg fall bp": round(g.drop_bp.mean(), 0), **stat(g, mkt, slip_bp=slip_bp)}
                                       for k, g in l5.groupby(q, observed=True)])
    return out
