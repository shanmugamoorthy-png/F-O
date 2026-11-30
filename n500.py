"""Helpers for the Nifty 500 daily-history download (pure python, no streamlit)."""
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
EPOCH_1980 = 315532800


def parse_daily(j):
    """Dhan daily-candle answer -> [(day, open, close, volume)]. Timestamps may be Unix or 1980-based; a daily candle is stamped at
    midnight IST or UTC, so both readings are tried and the one that lands on fewer Saturdays / Sundays wins."""
    j = j.get("data") or j
    ts, op, cl, vo = j.get("timestamp") or [], j.get("open") or [], j.get("close") or [], j.get("volume") or []
    if not ts or len(op) != len(ts) or len(cl) != len(ts):
        return []
    off = EPOCH_1980 if datetime.fromtimestamp(ts[0], IST).year < 2020 else 0
    best = None
    for tz in (IST, timezone.utc):
        days = [datetime.fromtimestamp(t + off, tz) for t in ts]
        weekend = sum(d.weekday() >= 5 for d in days)
        if best is None or weekend < best[0]:
            best = (weekend, days)
    out = []
    for i, d in enumerate(best[1]):
        if d.weekday() >= 5 or op[i] is None or cl[i] is None or not (op[i] > 0 and cl[i] > 0):
            continue
        out.append((f"{d:%Y-%m-%d}", float(op[i]), float(cl[i]), float(vo[i]) if i < len(vo) and vo[i] is not None else 0.0))
    return out
