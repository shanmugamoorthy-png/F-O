from datetime import datetime
import n500, wmom
import numpy as np


def _ts(day, hour, tz):
    return int(datetime.strptime(day, "%Y-%m-%d").replace(hour=hour, tzinfo=tz).timestamp())


def test_midnight_ist_and_utc_and_1980():
    days = ["2026-03-02", "2026-03-03", "2026-03-04", "2026-03-05", "2026-03-06", "2026-03-09"]
    for hour, tz in ((0, n500.IST), (0, n500.timezone.utc), (5, n500.timezone.utc)):
        ts = [_ts(d, hour, tz) for d in days]
        j = {"timestamp": ts, "open": [1.0] * 6, "close": [2.0] * 6, "volume": [5] * 6}
        assert [r[0] for r in n500.parse_daily(j)] == days
    j = {"data": {"timestamp": [_ts(d, 0, n500.IST) - n500.EPOCH_1980 for d in days], "open": [1.0] * 6, "close": [2.0] * 6}}
    assert [r[0] for r in n500.parse_daily(j)] == days


def test_bad_rows_dropped():
    ts = [_ts("2026-03-02", 0, n500.IST), _ts("2026-03-03", 0, n500.IST)]
    assert len(n500.parse_daily({"timestamp": ts, "open": [None, 3.0], "close": [2.0, 2.0], "volume": [1, 1]})) == 1
