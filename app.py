"""F&O price-model alerts (paper only). Intraday: the NIFTY dashboard's price model on every F&O stock, Telegram alert at
signal strength 1.7x+, exit 15:25. Weekly: market-neutral swing list (long top 10 / short bottom 10), Friday to Friday.
Research tests were removed after review; a full research copy is kept separately."""
import gc
import os
import sqlite3
import threading
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import streamlit as st

IST = ZoneInfo("Asia/Kolkata")
BASE = "https://api.dhan.co/v2"
CID = os.getenv("DHAN_CLIENT_ID")
TOKEN = os.getenv("DHAN_ACCESS_TOKEN")
# Automatic daily token: set DHAN_PIN (6-digit Dhan PIN) and DHAN_TOTP_SECRET (the TOTP setup key) in Render.
DHAN_PIN = os.environ.get("DHAN_PIN", "").strip()
DHAN_TOTP_SECRET = os.environ.get("DHAN_TOTP_SECRET", "").replace(" ", "").strip()
AUTO_TOKEN = False   # automatic PIN + TOTP token removed on request: set DHAN_ACCESS_TOKEN by hand (it is renewed while still valid)
HAVE_TOKEN = bool(TOKEN or AUTO_TOKEN)
DB = os.getenv("DB_PATH", "fno.db")
TG_TOKEN = os.environ.get("TG_TOKEN", "").strip().strip("\"'").strip()
if TG_TOKEN.lower().startswith("bot"):
    TG_TOKEN = TG_TOKEN[3:]
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip().strip("\"'").strip()
LOCK = threading.Lock()


def db():
    return sqlite3.connect(DB, check_same_thread=False)


_TG = {"on": None}


def tg_on():
    """Telegram alerts switch (saved in the database, so it survives restarts). Default: on."""
    if _TG["on"] is None:
        try:
            with LOCK:
                c = db()
                c.execute("CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT, at REAL)")
                r = c.execute("SELECT v FROM kv WHERE k='tg_on'").fetchone()
                c.close()
            _TG["on"] = not (r and r[0] == "0")
        except Exception:
            return True
    return _TG["on"]


def tg_set(on):
    _TG["on"] = bool(on)
    with LOCK:
        c = db()
        c.execute("CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT, at REAL)")
        c.execute("INSERT OR REPLACE INTO kv VALUES('tg_on', ?, ?)", ("1" if on else "0", time.time()))
        c.commit()
        c.close()


def send_telegram(text, force=False):
    """force=True: sent even when the alerts switch is off (test message, token problems)."""
    if not (TG_TOKEN and TG_CHAT_ID):
        return False, "TG_TOKEN / TG_CHAT_ID not set in Render"
    if not force and not tg_on():
        return False, "Telegram alerts are switched off"
    try:
        r = requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
                          data={"chat_id": TG_CHAT_ID, "text": text}, timeout=20)
        return r.ok, f"HTTP {r.status_code} {'' if r.ok else r.text[:120]}"
    except Exception as e:
        return False, str(e).replace(TG_TOKEN, "***")


@st.cache_resource
def token_state():
    return {"token": TOKEN or "", "at": 0.0, "tried": 0.0, "msg": "", "loaded": False}


def cur_token():
    return token_state()["token"]


def _totp(secret, t=None):
    """6-digit time-based code (RFC 6238, 30 s, SHA-1) - the same number an authenticator app shows."""
    import base64, hashlib, hmac, struct
    key = base64.b32decode(secret.upper() + "=" * (-len(secret) % 8))
    msg = struct.pack(">Q", int((t or time.time()) // 30))
    h = hmac.new(key, msg, hashlib.sha1).digest()
    o = h[-1] & 15
    return f"{(struct.unpack('>I', h[o:o + 4])[0] & 0x7FFFFFFF) % 1000000:06d}"


def _token_from(j):
    if isinstance(j, dict):
        for k in ("accessToken", "access_token", "token"):
            if isinstance(j.get(k), str) and len(j[k]) > 40:
                return j[k]
        for v in j.values():
            t = _token_from(v)
            if t:
                return t
    return ""


def _token_store(tok, how):
    ts_ = token_state()
    ts_.update(token=tok, at=time.time(), msg=f"{how} at {datetime.now(IST):%d %b %H:%M}")
    try:
        with LOCK:
            c = sqlite3.connect(DB, check_same_thread=False, timeout=30)
            c.execute("CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT, at REAL)")
            c.execute("INSERT OR REPLACE INTO kv VALUES('dhan_token', ?, ?)", (tok, time.time()))
            c.execute("INSERT OR REPLACE INTO kv VALUES('dhan_token_env', ?, ?)", (TOKEN or "", time.time()))
            c.commit()
            c.close()
    except Exception as e:
        print("token save error:", e)


def token_refresh(force=False):
    """Keep the Dhan token fresh without manual work. With DHAN_PIN + DHAN_TOTP_SECRET a new 24-hour token is
    generated; otherwise the current token is renewed while it is still valid. Never more than one try per 10 minutes."""
    ts_ = token_state()
    if not ts_["loaded"]:                               # after a restart: reuse the token saved earlier, if newer
        ts_["loaded"] = True
        try:
            with LOCK:
                c = sqlite3.connect(DB, check_same_thread=False, timeout=30)
                c.execute("CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT, at REAL)")
                r = c.execute("SELECT v, at FROM kv WHERE k='dhan_token'").fetchone()
                e_ = c.execute("SELECT v FROM kv WHERE k='dhan_token_env'").fetchone()
                c.close()
            same_env = bool(e_) and e_[0] == (TOKEN or "")          # a token typed into Render since then wins
            if r and r[0] and time.time() - r[1] < 23 * 3600 and same_env:
                ts_.update(token=r[0], at=r[1], msg=f"saved token from {datetime.fromtimestamp(r[1], IST):%d %b %H:%M}")
        except Exception:
            pass
    now = datetime.now(IST)
    age = time.time() - ts_["at"] if ts_["at"] else 1e9
    morning = now.hour * 60 + now.minute >= 8 * 60 + 20 and datetime.fromtimestamp(ts_["at"] or 0, IST).date() < now.date()
    due = force or age > 20 * 3600 or (morning and now.weekday() < 5)
    if not due or time.time() - ts_["tried"] < 600 or not CID:
        return
    ts_["tried"] = time.time()
    try:
        if AUTO_TOKEN:
            tok = ""
            for _k, _dt in enumerate((0, -30, 30)):              # "Invalid TOTP" is often a few seconds of clock difference: also try the neighbouring 30 s codes
                r = requests.post("https://auth.dhan.co/app/generateAccessToken", timeout=20,
                                  params={"dhanClientId": CID, "pin": DHAN_PIN, "totp": _totp(DHAN_TOTP_SECRET, time.time() + _dt)})
                tok = _token_from(r.json()) if r.ok else ""
                if tok or "Invalid TOTP" not in r.text:
                    break
                time.sleep(2)
            if tok:
                _token_store(tok, "new token generated")
            else:
                ts_["msg"] = f"token generation failed at {now:%H:%M}: HTTP {r.status_code} {r.text[:120]}"
        elif ts_["token"]:
            r = requests.get(BASE + "/RenewToken", timeout=20, headers={"access-token": ts_["token"], "dhanClientId": CID})
            tok = _token_from(r.json()) if r.ok else ""
            if tok:
                _token_store(tok, "token renewed")
            else:
                ts_["msg"] = f"token renew failed at {now:%H:%M}: HTTP {r.status_code} {r.text[:120]}"
    except Exception as e:
        ts_["msg"] = f"token refresh error at {now:%H:%M}: {str(e)[:120]}"
    if "failed" in ts_["msg"] or "error" in ts_["msg"]:
        try:
            if ts_.get("warned") != f"{now:%Y-%m-%d}":
                ts_["warned"] = f"{now:%Y-%m-%d}"
                send_telegram("F-O: automatic Dhan token update did not work. " + ts_["msg"][:200]
                              + "\nPlease set DHAN_ACCESS_TOKEN by hand today.", force=True)
        except Exception:
            pass


@st.cache_resource
def hist_state():
    return {"running": False, "done": 0, "total": 0, "msg": "", "rows": 0, "errs": [], "probe": [], "an_running": False}


def hist_post(body, nocid=False, path="/charts/rollingoption"):
    for _ in range(4):
        hd = {"access-token": cur_token(), "client-id": CID, "Content-Type": "application/json", "Accept": "application/json"}
        if nocid:
            hd.pop("client-id")
        r = requests.post(BASE + path, json=body, timeout=40, headers=hd)
        bad_tok = r.status_code in (401, 403) or (r.status_code == 400 and "nvalid Token" in r.text)   # Dhan answers 400 DH-906 "Invalid Token"
        if bad_tok and _ == 0:                              # token rejected: try a fresh one once
            token_refresh(force=True)
            continue
        if r.status_code != 429:
            break
        time.sleep(3)
    if not r.ok:
        raise RuntimeError(f"HTTP {r.status_code} {r.text[:260]}")
    return r.json()


def fno_ids():
    """NSE equity security ids of every stock that has stock options (F&O), read from Dhan's public instrument list."""
    import csv, re
    r = requests.get("https://images.dhan.co/api-data/api-scrip-master.csv", stream=True, timeout=180)
    rd = csv.reader(x.decode("utf-8", "ignore") for x in r.iter_lines())
    hd = next(rd)
    ix = {n: hd.index(n) for n in ("SEM_EXM_EXCH_ID", "SEM_SEGMENT", "SEM_SMST_SECURITY_ID", "SEM_INSTRUMENT_NAME", "SEM_TRADING_SYMBOL", "SEM_SERIES")}
    top, fno, eq = max(ix.values()), set(), {}
    for row in rd:
        if len(row) <= top or row[ix["SEM_EXM_EXCH_ID"]] != "NSE":
            continue
        sym = row[ix["SEM_TRADING_SYMBOL"]]
        if row[ix["SEM_INSTRUMENT_NAME"]] == "OPTSTK":
            m = re.match(r"^(.+?)-(\d{1,2}[A-Za-z]{3}\d{4}|[A-Za-z]{3}\d{4})-", sym)
            if m:
                fno.add(m.group(1))
        elif row[ix["SEM_SEGMENT"]] == "E" and row[ix["SEM_SERIES"]] == "EQ":
            eq[sym] = row[ix["SEM_SMST_SECURITY_ID"]]
    return {k: eq[k] for k in sorted(fno) if k in eq}


def fno_job(days):
    """Research download: 5-min closes of every F&O stock, stored compactly (one row per stock per day)."""
    h = hist_state()
    h.update(running=True, done=0, total=0, msg="looking up F&O stocks...", rows=0, errs=[], probe=[])
    try:
        ids = fno_ids()
        h["probe"].append(f"{len(ids)} F&O stocks found, e.g. " + ", ".join(list(ids)[:6]))
        with LOCK:
            c = db()
            c.execute("CREATE TABLE IF NOT EXISTS fnod(sym TEXT, day TEXT, b BLOB, PRIMARY KEY(sym, day))")
            # fnov = the same 5-min bars' HIGH, LOW and VOLUME (3 x 75 float32 per stock per day). Days count as
            # downloaded only when they are in fnov too, so one full run fills volume for the old history.
            c.execute("CREATE TABLE IF NOT EXISTS fnov(sym TEXT, day TEXT, b BLOB, PRIMARY KEY(sym, day))")
            have = {}
            for sy, dd in c.execute("SELECT sym, day FROM fnov"):
                have.setdefault(sy, set()).add(dd)
            c.commit()
            c.close()
        now_ = datetime.now(IST)
        today = now_.date()
        small = days <= 15                                      # daily top-up: fill every missing day, today too once the market is over
        lim = today + timedelta(days=1) if small and now_.hour * 60 + now_.minute >= 935 else today
        a0, wins = today - timedelta(days=days), []
        while a0 <= today:
            wins.append((a0, min(a0 + timedelta(days=85), today + timedelta(days=1))))
            a0 += timedelta(days=85)
        h["total"], bad, n = len(ids) * len(wins), 0, 0
        for sy, sid in ids.items():
            for a, b in wins:
                n += 1
                h["done"], h["msg"] = n, f"{n}/{h['total']} requests ({sy})"
                wd = [x for x in (a + timedelta(days=k) for k in range((b - a).days)) if x.weekday() < 5 and x < lim]
                if wd and sum(x.strftime("%Y-%m-%d") in have.get(sy, ()) for x in wd) >= (0.999 if small else 0.8) * len(wd):
                    continue
                body = {"securityId": sid, "exchangeSegment": "NSE_EQ", "instrument": "EQUITY", "interval": "5", "oi": False,
                        "fromDate": a.strftime("%Y-%m-%d"), "toDate": b.strftime("%Y-%m-%d")}
                try:
                    j = hist_post(body, path="/charts/intraday")
                    j = j.get("data") or j
                    ts, cl = j.get("timestamp") or [], j.get("close") or []
                    hi, lo, vo = j.get("high") or [], j.get("low") or [], j.get("volume") or []
                    if ts:
                        off = 315532800 if datetime.fromtimestamp(ts[0], IST).year < 2020 else 0
                        dd, dv = {}, {}
                        for i_, (t_, v_) in enumerate(zip(ts, cl)):
                            x = datetime.fromtimestamp(t_ + off, IST)
                            k = (x.hour * 60 + x.minute - 555) // 5
                            if x.weekday() < 5 and 0 <= k < 75:
                                dd.setdefault(f"{x:%Y-%m-%d}", np.full(75, np.nan, np.float32))[k] = v_
                                hv = dv.setdefault(f"{x:%Y-%m-%d}", np.full((3, 75), np.nan, np.float32))
                                hv[0, k] = hi[i_] if i_ < len(hi) and hi[i_] is not None else np.nan
                                hv[1, k] = lo[i_] if i_ < len(lo) and lo[i_] is not None else np.nan
                                hv[2, k] = vo[i_] if i_ < len(vo) and vo[i_] is not None else np.nan
                        rows = [(sy, k_, v_.tobytes()) for k_, v_ in dd.items() if np.isfinite(v_).sum() >= 70]
                        rowv = [(sy, k_, dv[k_].tobytes()) for k_, v_ in dd.items() if np.isfinite(v_).sum() >= 70]
                        with LOCK:
                            c = db()
                            c.executemany("INSERT OR REPLACE INTO fnod VALUES(?,?,?)", rows)
                            c.executemany("INSERT OR REPLACE INTO fnov VALUES(?,?,?)", rowv)
                            c.commit()
                            c.close()
                        h["rows"] += len(rows)
                    bad = 0
                except Exception as e:
                    bad += 1
                    if len(h["errs"]) < 5:
                        h["errs"].append(f"{sy} {a}: {str(e)[:160]}")
                    if "401" in str(e) or "DH-906" in str(e) or bad >= 60:
                        h["msg"] = "stopped: token problem or too many errors in a row"
                        return
                time.sleep(0.3)
        h["msg"] = "finished"
    except Exception as e:
        h["msg"] = f"failed: {e}"
    finally:
        h["running"] = False


def fno_feats(C):
    """The same 12 price features as the NIFTY model, for all days x bars 09:15+12..14:30 at once. C = days x 75 closes."""
    from numpy.lib.stride_tricks import sliding_window_view as swv
    ks = np.arange(12, 64)
    dif = np.diff(C, axis=1, prepend=C[:, :1]) / C * 1e4
    sw = swv(dif, 12, axis=1).std(axis=-1)
    rmax, rmin = np.maximum.accumulate(C, axis=1), np.minimum.accumulate(C, axis=1)
    lag = lambda a: np.concatenate([[0.0], a[:-1]])
    pr, prr = lag((C[:, -1] / C[:, 0] - 1) * 1e4), lag((C.max(1) - C.min(1)) / C[:, 0] * 1e4)
    gap = np.concatenate([[0.0], (C[1:, 0] / C[:-1, -1] - 1) * 1e4])
    er = (C[:, :10].max(1) - C[:, :10].min(1)) / C[:, 0] * 1e4
    sh = (C.shape[0], len(ks))
    X = [(C[:, ks] / C[:, ks - n] - 1) * 1e4 for n in (1, 3, 6, 12)]
    X += [(C[:, ks] / C[:, :1] - 1) * 1e4, (C[:, ks] - rmin[:, ks]) / (rmax[:, ks] - rmin[:, ks] + 1e-9), sw[:, ks - 11],
          np.broadcast_to(er[:, None], sh), np.broadcast_to(5 * ks / 375, sh), np.broadcast_to(pr[:, None], sh),
          np.broadcast_to(prr[:, None], sh), np.broadcast_to(gap[:, None], sh)]
    return np.stack(X, -1), (C[:, -1:] / C[:, ks] - 1) * 1e4, (C[:, -1:] / C[:, ks + 1] - 1) * 1e4


def sector_map():
    """Stock -> industry, from NSE's Nifty 500 list saved in the repo as sectors.csv (next to app.py)."""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sectors.csv")
    if not os.path.exists(p):
        return {}
    d = pd.read_csv(p)
    return dict(zip(d["Symbol"].astype(str).str.strip(), d["Industry"].astype(str).str.strip()))


# ======================= Monthly momentum: settings and price panel =======================
MOM_TOP = 20             # stocks held
MOM_COST = 25.0          # bp per 100% of the portfolio replaced (delivery: STT 0.1% x2, stamp, exchange, GST, DP)


def _daily_panel(progress=None, since="0000"):
    """Daily 09:20 price and 15:25 close of every stock (days x stocks) from the stored 5-min history."""
    with LOCK:
        c = db()
        syms = [r[0] for r in c.execute("SELECT sym FROM fnod GROUP BY sym HAVING COUNT(*) >= 200 ORDER BY sym")]
        c.close()
    op, cl = {}, {}
    for n_, sy in enumerate(syms):
        if progress and n_ % 10 == 0:
            progress(f"Monthly momentum: loading {n_ + 1}/{len(syms)}")
        with LOCK:
            c = db()
            rows = c.execute("SELECT day, b FROM fnod WHERE sym=? AND day>=? ORDER BY day", (sy, since)).fetchall()
            c.close()
        o_, c_ = {}, {}
        for d, b in rows:
            a = np.frombuffer(b, np.float32)
            v = a[np.isfinite(a) & (a > 0)]
            if len(v) >= 30:
                o_[d], c_[d] = float(v[0]), float(v[-1])
        op[sy], cl[sy] = pd.Series(o_), pd.Series(c_)
    O, C = pd.DataFrame(op).sort_index(), pd.DataFrame(cl).sort_index()
    good = C.notna().sum(axis=1) >= 0.5 * C.shape[1]          # drop thin days (holidays / partial downloads)
    return O[good], C[good]


# ======================= Monthly momentum: forward paper list =======================
def mom_db():
    with LOCK:
        c = db()
        c.execute("""CREATE TABLE IF NOT EXISTS mompaper(mon_day TEXT, sym TEXT, rnk INTEGER, score REAL, ref REAL,
                     entry_day TEXT, entry REAL, exit_day TEXT, exit REAL, bp REAL, note TEXT, PRIMARY KEY(mon_day, sym))""")
        c.execute("""CREATE TABLE IF NOT EXISTS momstat(mon_day TEXT PRIMARY KEY, entry_day TEXT, exit_day TEXT, n INTEGER,
                     mkt_bp REAL, list_bp REAL)""")
        c.commit()
        c.close()


def mom_rank(upto=None):
    """12-1 momentum ranking on the latest stored day (or `upto`). Returns (day, Series of scores, Series of closes)."""
    since = (datetime.now(IST) - timedelta(days=430)).strftime("%Y-%m-%d")
    O, C = _daily_panel(since=since)
    if upto:
        C = C[C.index <= upto]
    if len(C) < 253:
        raise RuntimeError(f"only {len(C)} trading days stored in the last 14 months (need 253)")
    t = len(C) - 1
    sc = (C.iloc[t - 21] / C.iloc[t - 252] - 1).dropna()
    sc = sc[C.iloc[t].reindex(sc.index).notna()]                       # must have today's close
    return str(C.index[t]), sc.sort_values(ascending=False), C.iloc[t]


def _first_px(day):
    """09:20 price (first 5-min close) of every stock on one day, from the stored history."""
    with LOCK:
        c = db()
        rows = c.execute("SELECT sym, b FROM fnod WHERE day=?", (day,)).fetchall()
        c.close()
    out = {}
    for sy, b in rows:
        a = np.frombuffer(b, np.float32)
        v = a[np.isfinite(a) & (a > 0)]
        if len(v) >= 30:
            out[sy] = float(v[0])
    return out


def mom_make_list(day=None, note=""):
    """Rank and save the top 20; send them on Telegram."""
    mom_db()
    d0, sc, cl = mom_rank(day)
    top = sc.head(MOM_TOP)
    with LOCK:
        c = db()
        for k, (sy, v) in enumerate(top.items(), 1):
            c.execute("INSERT OR IGNORE INTO mompaper(mon_day, sym, rnk, score, ref, note) VALUES(?,?,?,?,?,?)",
                      (d0, sy, k, float(v), float(cl[sy]), note))
        c.commit()
        c.close()
    lines = "\n".join(f"{k}. {sy} ({v * 100:+.0f}% over 12-1 months)" for k, (sy, v) in enumerate(top.items(), 1))
    send_telegram(f"MONTHLY MOMENTUM PAPER LIST (data of {d0}, {len(sc)} stocks ranked){' - ' + note if note else ''}\n{lines}\n"
                  "Buy equally at the next trading day 09:20, hold until the first trading day of next month 09:20. "
                  "Paper only. Research, not advice.")
    return d0


def mom_step(now):
    """Run once a day after the history top-up (15:50+): record entries/exits from today's stored 09:20 prices,
    and on the last trading day of the month make the next list."""
    mom_db()
    ls = live_state()
    d_s = now.strftime("%Y-%m-%d")
    px = _first_px(d_s)
    if len(px) < 0.5 * MOM_MIN:
        ls["note"] = f"monthly list: today's prices not stored yet ({len(px)} stocks)"
        return False
    with LOCK:
        c = db()
        ent = c.execute("SELECT mon_day, sym FROM mompaper WHERE entry IS NULL AND mon_day < ?", (d_s,)).fetchall()
        opn = c.execute("SELECT mon_day, sym, entry, entry_day FROM mompaper WHERE entry IS NOT NULL AND exit IS NULL "
                        "AND substr(entry_day,1,7) < ?", (d_s[:7],)).fetchall()
        c.close()
    done = {}
    with LOCK:                                                           # exits first: first trading day of a new month
        c = db()
        for md, sy, e, ed in opn:
            if sy in px:
                bp = (px[sy] / e - 1) * 1e4
                c.execute("UPDATE mompaper SET exit_day=?, exit=?, bp=? WHERE mon_day=? AND sym=?", (d_s, px[sy], bp, md, sy))
                done.setdefault((md, ed), []).append(bp)
        for md, sy in ent:                                               # then the new list's entries
            if sy in px:
                c.execute("UPDATE mompaper SET entry_day=?, entry=? WHERE mon_day=? AND sym=?", (d_s, px[sy], md, sy))
        c.commit()
        c.close()
    for (md, ed), bps in done.items():                                   # month result vs the market
        e_px = _first_px(ed)
        mk = [(px[s_] / e_px[s_] - 1) * 1e4 for s_ in e_px if s_ in px]
        mkt = float(np.mean(np.clip(mk, -5000, 5000))) if mk else float("nan")
        lb = float(np.mean(bps))
        with LOCK:
            c = db()
            c.execute("INSERT OR REPLACE INTO momstat VALUES(?,?,?,?,?,?)", (md, ed, d_s, len(bps), mkt, lb))
            c.commit()
            c.close()
        send_telegram(f"MONTHLY MOMENTUM RESULT (list of {md}, {ed} to {d_s}): top 20 {lb:+.0f} bp, all F&O stocks {mkt:+.0f} bp, "
                      f"difference {lb - mkt:+.0f} bp (before costs; about 25 bp x share replaced). Research, not advice.")
    # make the next list: on the last trading day of the month, or (fallback) the first day of a month that has none
    with LOCK:
        c = db()
        have = {r[0][:7] for r in c.execute("SELECT DISTINCT mon_day FROM mompaper")}
        c.close()
    nxt = now + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    if nxt.month != now.month and d_s[:7] not in have:
        mom_make_list()
        ls["note"] = f"monthly list made for {d_s}"
    else:
        prev = (now.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
        if prev not in have and have and d_s[8:] <= "07":                 # missed month-end (holiday): make it now, late
            with LOCK:
                c = db()
                last_prev = c.execute("SELECT MAX(day) FROM fnod WHERE day < ?", (d_s[:7] + "-01",)).fetchone()[0]
                c.close()
            if last_prev:
                md = mom_make_list(last_prev, note="late: made after the month-end close, entry at today's 09:20")
                with LOCK:
                    c = db()
                    for (sy,) in c.execute("SELECT sym FROM mompaper WHERE mon_day=? AND entry IS NULL", (md,)).fetchall():
                        if sy in px:
                            c.execute("UPDATE mompaper SET entry_day=?, entry=? WHERE mon_day=? AND sym=?", (d_s, px[sy], md, sy))
                    c.commit()
                    c.close()
    return True


MOM_MIN = 150            # stocks that must have today's prices before the monthly step runs


# ======================= Top-20 stock tag for the intraday alerts =======================
PS_COST = 10.0           # bp round trip (intraday cash, as in the live review rule)
PS_MIN_TR = 8            # a stock needs this many earlier out-of-sample trades to be ranked


def _oos_trades(progress=lambda m: None):
    """Every out-of-sample paper trade the live intraday model would have made: one model per stock, refitted each
    year on earlier days only, same 1.7x rule, first signal of the day, held to the close."""
    with LOCK:
        c = db()
        syms = [r[0] for r in c.execute("SELECT sym FROM fnod GROUP BY sym HAVING COUNT(*) >= 450 ORDER BY sym")]
        c.close()
    rec = []
    for n_, sy in enumerate(syms):
        if n_ % 5 == 0:
            progress(f"Best-stock test: walk-forward on stock {n_ + 1}/{len(syms)} (takes a few minutes)")
        with LOCK:
            c = db()
            rows = c.execute("SELECT day, b FROM fnod WHERE sym=? ORDER BY day", (sy,)).fetchall()
            c.close()
        C = np.array([np.frombuffer(r[1], np.float32) for r in rows], float)
        C = np.take_along_axis(C, np.maximum.accumulate(np.where(np.isnan(C), 0, np.arange(75)), axis=1), axis=1)
        ok = ~np.isnan(C[:, 0]) & (C.min(1) > 0)
        C, days = C[ok], np.array([r[0] for r, o in zip(rows, ok) if o])
        if len(C) < 450:
            continue
        X3, Y3, _ = fno_feats(C)
        yrs = np.array([d[:4] for d in days])
        for Y in sorted(set(yrs)):
            tr, te = days < f"{Y}-01-01", yrs == Y
            if tr.sum() < 250 or not te.any():
                continue
            Xt = X3[tr].reshape(-1, 12)
            mu, sd = Xt.mean(0), Xt.std(0) + 1e-9
            A = (Xt - mu) / sd
            yv = Y3[tr].reshape(-1)
            w = np.linalg.solve(A.T @ A + 0.1 * len(A) * np.eye(12), A.T @ (yv - yv.mean()))
            thr = np.percentile(np.abs(A @ w), 90)
            P = ((X3[te] - mu) / sd) @ w                                     # test days x 52 bars
            R = np.abs(P) / thr
            for di, d in zip(np.where(te)[0], days[te]):
                hit = np.where(R[di - np.where(te)[0][0]] >= SIG_MIN)[0]
                if len(hit):
                    j = hit[0]
                    sg_ = float(np.sign(P[di - np.where(te)[0][0], j]))
                    rec.append((sy, d, Y, sg_ * float(Y3[di, j]), 12 + int(j), sg_))
            del A, Xt
        del C, X3, Y3
        if n_ % 20 == 0:
            gc.collect()
    a = pd.DataFrame(rec, columns=["sym", "day", "yr", "bp", "k", "sg"])
    a["net"] = a.bp - PS_COST
    return a


TOP_N = 20


def top20_save(a):
    """Rank stocks by ALL their out-of-sample results so far (8+ trades) and keep the top 20 as the tag list."""
    g = a.groupby("sym").agg(n=("net", "size"), m=("net", "mean"))
    g = g[g.n >= PS_MIN_TR].sort_values("m", ascending=False).head(TOP_N)
    asof = datetime.now(IST).strftime("%Y-%m-%d")
    with LOCK:
        c = db()
        c.execute("CREATE TABLE IF NOT EXISTS top20(asof TEXT, sym TEXT, rnk INTEGER, m REAL, n INTEGER)")
        c.execute("DELETE FROM top20")
        c.executemany("INSERT INTO top20 VALUES(?,?,?,?,?)", [(asof, sy, k, float(r.m), int(r.n))
                                                             for k, (sy, r) in enumerate(g.iterrows(), 1)])
        c.commit()
        c.close()
    live_state()["top20"], live_state()["top20_asof"] = set(g.index), asof


def top20_load():
    """(as-of day, set of symbols) of the saved list, or ("", set())."""
    try:
        with LOCK:
            c = db()
            rows = c.execute("SELECT asof, sym FROM top20").fetchall()
            c.close()
        return (rows[0][0] if rows else ""), {r[1] for r in rows}
    except Exception:
        return "", set()


def top20_build():
    ls = live_state()
    ls["busy"] = "building the top-20 list..."
    try:
        top20_save(_oos_trades())
        ls["note"] = "top-20 list rebuilt"
    finally:
        ls["busy"] = ""
        gc.collect()


# ======================= Weekly swing paper list (forward test of SWING v2) =======================
SW_K = 10          # stocks long and stocks short each week
SW_MIN = 40        # need at least this many stocks with data on the decision day


def swing_build(syms):
    """Features for every stock-day (same as SWING v2) plus the target where the 5-day outcome is already known."""
    F, FW, V, DY, SY, DC = [], [], [], [], [], []
    for sy in syms:
        with LOCK:
            c = db()
            rows = c.execute("SELECT day, b FROM fnod WHERE sym=? ORDER BY day", (sy,)).fetchall()
            c.close()
        days = np.array([r[0] for r in rows])
        C = np.array([np.frombuffer(r[1], np.float32) for r in rows], float)
        if not len(C):
            continue
        ix = np.where(np.isnan(C), 0, np.arange(75))
        C = np.take_along_axis(C, np.maximum.accumulate(ix, axis=1), axis=1)
        ok = ~np.isnan(C[:, 0]) & (C.min(1) > 0)
        C, days = C[ok], days[ok]
        n = len(days)
        if n < 200:
            continue
        O, D = C[:, 0], C[:, -1]
        sh = lambda a, k: np.concatenate([np.full(k, np.nan), a[:-k]])
        dr = np.concatenate([[np.nan], D[1:] / D[:-1] - 1])
        sD = pd.Series(D)
        vs = pd.Series(dr).rolling(20).std().to_numpy()
        mx, mn, ma = sD.rolling(20).max().to_numpy(), sD.rolling(20).min().to_numpy(), sD.rolling(20).mean().to_numpy()
        v = np.maximum(vs, 1e-4)
        feats = [(D / sh(D, k) - 1) / v for k in (1, 3, 5, 10, 20, 60)]
        feats += [(sh(D, 20) / sh(D, 120) - 1) / v, (D - mn) / (mx - mn + 1e-9), (D / ma - 1) / v, (O / sh(D, 1) - 1) / v,
                  (D / O - 1) / v, (C[:, -1] / C[:, -13] - 1) / v, np.log(v)]
        fwd = np.full(n, np.nan)
        fwd[:n - 5] = D[5:] / O[1:n - 4] - 1
        dd = days.astype("datetime64[D]")
        span = np.full(n, 99.0)
        span[:n - 5] = (dd[5:] - dd[:-5]).astype(float)
        X = np.stack(feats, 1)
        okf = np.isfinite(vs) & (np.arange(n) >= 120) & np.isfinite(X).all(1)
        F.append(np.clip(X[okf], -8, 8))
        FW.append(np.where(span <= 11, fwd, np.nan)[okf])
        V.append(v[okf])
        DY.append(days[okf])
        DC.append(D[okf])
        SY.append(np.array([sy] * int(okf.sum()), dtype=object))
    F, FW, V, DY, SY, DC = (np.concatenate(x) for x in (F, FW, V, DY, SY, DC))
    F = (pd.DataFrame(F) - pd.DataFrame(F).groupby(DY).transform("mean")).to_numpy()
    mk = pd.Series(FW).groupby(DY).transform("mean").to_numpy()
    return F, np.clip((FW - mk) / V, -8, 8), DY, SY, DC


BIG_SIGMA = 3.0    # a day's move counts as "big" when it is more than 3x the stock's normal daily move (std of the 20 days before)


def big_move_tag(D, today_px=None, last=1):
    """Text tag when a stock just made an unusually big move (results, news). D = daily closes, oldest first.
    last=1 checks yesterday (intraday alerts); last=5 checks the last 5 days (weekly list)."""
    D = np.asarray(D, float)
    D = D[np.isfinite(D) & (D > 0)]
    if len(D) < 21 + last:
        return ""
    dr = D[1:] / D[:-1] - 1
    sd = float(np.std(dr[-(20 + last):-last]))
    if sd <= 0:
        return ""
    parts = [f"{r * 100:+.1f}%" for r in dr[-last:] if abs(r) > BIG_SIGMA * sd]
    if parts:
        parts = [("yesterday " if last == 1 else "") + ", ".join(parts) + ("" if last == 1 else " in the last 5 days")]
    if today_px:
        t = today_px / D[-1] - 1
        if abs(t) > BIG_SIGMA * sd:
            parts.append(f"today {t * 100:+.1f}%")
    return ("after big move: " + "; ".join(parts)) if parts else ""


def daily_closes(sym, upto, n=30, include=True):
    """Last n daily closes of a stock up to a day (the day itself included or not)."""
    with LOCK:
        c = db()
        rows = c.execute(f"SELECT b FROM fnod WHERE sym=? AND day {'<=' if include else '<'} ? ORDER BY day DESC LIMIT ?",
                         (sym, upto, n)).fetchall()
        c.close()
    out = []
    for (b,) in rows[::-1]:
        a = np.frombuffer(b, np.float32)
        a = a[np.isfinite(a)]
        if len(a):
            out.append(float(a[-1]))
    return out


def _add_col(table, col):
    with LOCK:
        c = db()
        if col not in [r[1] for r in c.execute(f"PRAGMA table_info({table})")]:
            c.execute(f"ALTER TABLE {table} ADD COLUMN {col} TEXT")
            c.commit()
        c.close()


def backfill_tags():
    """Give old rows (made before tagging existed) their big-move tag. Rows keep '' when there was no big move."""
    for table, key, last in (("fnopaper", "day", 1), ("swingpaper", "wk_day", 5)):
        with LOCK:
            c = db()
            try:
                rows = c.execute(f"SELECT {key}, sym, {'entry' if table == 'fnopaper' else 'NULL'} FROM {table} WHERE tag IS NULL").fetchall()
            except Exception:
                rows = []
            c.close()
        for d_, sy, px in rows:
            tg = big_move_tag(daily_closes(sy, d_, include=(table == "swingpaper")), px, last=last)
            with LOCK:
                c = db()
                c.execute(f"UPDATE {table} SET tag=? WHERE {key}=? AND sym=?", (tg, d_, sy))
                c.commit()
                c.close()


def swing_db():
    with LOCK:
        c = db()
        c.execute("""CREATE TABLE IF NOT EXISTS swingpaper(wk_day TEXT, sym TEXT, side TEXT, ref REAL, entry_day TEXT, entry REAL,
                     exit_day TEXT, exit REAL, bp REAL, PRIMARY KEY(wk_day, sym))""")
        c.commit()
        c.close()
    _add_col("swingpaper", "tag")


def swing_list(now, require_today=True):
    """Rank every F&O stock with the SWING v2 model; long the top, short the bottom; save and send on Telegram."""
    ls = live_state()
    swing_db()
    with LOCK:
        c = db()
        syms = [r[0] for r in c.execute("SELECT sym FROM fnod GROUP BY sym HAVING COUNT(*) >= 450 ORDER BY sym")]
        c.close()
    F, yx, DY, SY, DC = swing_build(syms)
    d_last = str(np.unique(DY)[-1])
    if require_today and d_last != now.strftime("%Y-%m-%d"):
        ls["note"] = f"weekly list: today's data not stored yet (latest {d_last}), will retry"
        return False
    tr = np.isfinite(yx)
    mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9
    A = (F[tr] - mu) / sd
    w = np.linalg.solve(A.T @ A + 0.1 * len(A) * np.eye(A.shape[1]), A.T @ (yx[tr] - yx[tr].mean()))
    te = np.where(DY == d_last)[0]
    if len(te) < SW_MIN:
        ls["note"] = f"weekly list: only {len(te)} stocks have data for {d_last}"
        return False
    p = ((F[te] - mu) / sd) @ w
    o = np.argsort(p)
    longs, shorts = te[o[-SW_K:]][::-1], te[o[:SW_K]]
    tags = {SY[g]: big_move_tag(daily_closes(SY[g], d_last), last=5) for g in list(longs) + list(shorts)}
    with LOCK:
        c = db()
        for g, side in [(g, "BUY") for g in longs] + [(g, "SELL") for g in shorts]:
            c.execute("INSERT OR IGNORE INTO swingpaper(wk_day, sym, side, ref, tag) VALUES(?,?,?,?,?)",
                      (d_last, SY[g], side, float(DC[g]), tags[SY[g]]))
        c.commit()
        c.close()
    nm = lambda g: SY[g] + (" ⚠" if tags[SY[g]] else "")
    warn = "".join(f"\n⚠ {s_}: {t_}" for s_, t_ in tags.items() if t_)
    send_telegram(f"WEEKLY PAPER LIST (data of {d_last}, {len(te)} stocks ranked)\nLONG: {', '.join(nm(g) for g in longs)}\n"
                  f"SHORT: {', '.join(nm(g) for g in shorts)}{warn}\n"
                  "Enter next trading morning 09:20, exit next Friday close. Paper only. Research, not advice.")
    ls["note"] = f"weekly list saved for {d_last}"
    return True


def swing_enter(now):
    """Next trading morning: record the 09:20 price as the entry of each listed stock. Returns how many are still waiting."""
    swing_db()
    d_s = now.strftime("%Y-%m-%d")
    with LOCK:
        c = db()
        pend = c.execute("SELECT wk_day, sym FROM swingpaper WHERE entry IS NULL AND wk_day < ?", (d_s,)).fetchall()
        c.close()
    if not pend:
        return 0
    ls = live_state()
    if not ls["ids"]:
        ls["ids"] = fno_ids()
    left = 0
    for wk, sy in pend:
        try:
            arr = day_bars(ls["ids"][sy], now.date())
            time.sleep(0.12)
            if np.isnan(arr[0]):
                left += 1
                continue
            with LOCK:
                c = db()
                c.execute("UPDATE swingpaper SET entry_day=?, entry=? WHERE wk_day=? AND sym=?", (d_s, float(arr[0]), wk, sy))
                c.commit()
                c.close()
        except Exception as e:
            left += 1
            ls["note"] = f"swing entry error {sy}: {str(e)[:100]}"
    return left


def swing_exit(now):
    """Friday after the close: exit last week's list at today's close and send the week's result."""
    swing_db()
    d_s = now.strftime("%Y-%m-%d")
    ls = live_state()
    with LOCK:
        c = db()
        op = c.execute("SELECT wk_day, sym, side, entry FROM swingpaper WHERE entry IS NOT NULL AND exit IS NULL AND wk_day < ?", (d_s,)).fetchall()
        c.close()
    if not op:
        return
    if not ls["ids"]:
        ls["ids"] = fno_ids()
    done = {}
    for wk, sy, side, entry in op:
        try:
            with LOCK:
                c = db()
                r = c.execute("SELECT b FROM fnod WHERE sym=? AND day=?", (sy, d_s)).fetchone()
                c.close()
            arr = np.frombuffer(r[0], np.float32).astype(float) if r else day_bars(ls["ids"][sy], now.date())
            ok = arr[~np.isnan(arr)]
            if not len(ok):
                continue
            bp = (1 if side == "BUY" else -1) * (ok[-1] / entry - 1) * 1e4
            with LOCK:
                c = db()
                c.execute("UPDATE swingpaper SET exit_day=?, exit=?, bp=? WHERE wk_day=? AND sym=?", (d_s, float(ok[-1]), float(bp), wk, sy))
                c.commit()
                c.close()
            done.setdefault(wk, []).append((side, bp))
        except Exception as e:
            ls["note"] = f"swing exit error {sy}: {str(e)[:100]}"
    for wk, lst in done.items():
        lg = [b for s, b in lst if s == "BUY"]
        sh_ = [b for s, b in lst if s == "SELL"]
        send_telegram(f"WEEKLY PAPER RESULT (list of {wk}): per trade {np.mean([b for _, b in lst]):+.0f} bp; "
                      f"long avg {np.mean(lg) if lg else 0:+.0f} bp ({len(lg)}), short avg {np.mean(sh_) if sh_ else 0:+.0f} bp ({len(sh_)}). Research, not advice.")


# ======================= Live paper alerts =======================
SIG_MIN = float(os.environ.get("SIG_MIN", "1.7"))      # alert only when the signal is at least this many times the entry threshold
STRONG = 2.5


@st.cache_resource
def live_state():
    return {"models": {}, "ids": {}, "fit_day": "", "scanned": -1, "closed": "", "hist": "", "note": "starting...",
            "last_scan": "", "thread": None, "busy": ""}


def day_bars(sid, day):
    """Today's 5-min closes of one stock, as an array of 75 (nan where missing)."""
    body = {"securityId": sid, "exchangeSegment": "NSE_EQ", "instrument": "EQUITY", "interval": "5", "oi": False,
            "fromDate": day.strftime("%Y-%m-%d"), "toDate": (day + timedelta(days=1)).strftime("%Y-%m-%d")}
    j = hist_post(body, path="/charts/intraday")
    j = j.get("data") or j
    ts, cl = j.get("timestamp") or [], j.get("close") or []
    arr = np.full(75, np.nan)
    if ts:
        off = 315532800 if datetime.fromtimestamp(ts[0], IST).year < 2020 else 0
        for t_, v_ in zip(ts, cl):
            x = datetime.fromtimestamp(t_ + off, IST)
            k = (x.hour * 60 + x.minute - 555) // 5
            if x.date() == day and 0 <= k < 75:
                arr[k] = v_
    return arr


def live_fit():
    """Train one model per stock on all stored history (same model as the backtest)."""
    ls = live_state()
    ls["busy"] = "training models..."
    ids = fno_ids()
    with LOCK:
        c = db()
        have = {r[0] for r in c.execute("SELECT sym FROM fnod GROUP BY sym HAVING COUNT(*) >= 450")}
        c.close()
    models = {}
    for sy, sid in ids.items():
        if sy not in have:
            continue
        with LOCK:
            c = db()
            rows = c.execute("SELECT day, b FROM fnod WHERE sym=? ORDER BY day", (sy,)).fetchall()
            c.close()
        C = np.array([np.frombuffer(r[1], np.float32) for r in rows], float)
        C = np.take_along_axis(C, np.maximum.accumulate(np.where(np.isnan(C), 0, np.arange(75)), axis=1), axis=1)
        ok = ~np.isnan(C[:, 0]) & (C.min(1) > 0)
        C, days = C[ok], [r[0] for r, o in zip(rows, ok) if o]
        if len(C) < 450:
            continue
        X3, Y3, _ = fno_feats(C)
        Xt = X3.reshape(-1, 12)
        mu, sd = Xt.mean(0), Xt.std(0) + 1e-9
        A = (Xt - mu) / sd
        yv = Y3.reshape(-1)
        w = np.linalg.solve(A.T @ A + 0.1 * len(A) * np.eye(12), A.T @ (yv - yv.mean()))
        models[sy] = dict(mu=mu, sd=sd, w=w, thr=float(np.percentile(np.abs(A @ w), 90)), prev=C[-1], prevday=days[-1], id=sid,
                           dc=C[-30:, -1].copy())
    ls["models"], ls["ids"] = models, ids
    gc.collect()
    ls["busy"] = ""
    ls["note"] = f"{len(models)} stock models ready"


def paper_db():
    with LOCK:
        c = db()
        c.execute("""CREATE TABLE IF NOT EXISTS fnopaper(day TEXT, sym TEXT, t_in TEXT, side TEXT, entry REAL, ratio REAL,
                     t_out TEXT, exit REAL, bp REAL, PRIMARY KEY(day, sym))""")
        c.commit()
        c.close()
    _add_col("fnopaper", "tag")
    _add_col("fnopaper", "top20")


def live_scan(now):
    """Look at every stock's finished 5-min bars; the first confident moment of the day makes one paper trade + Telegram alert."""
    ls = live_state()
    day = now.date()
    d_s = day.strftime("%Y-%m-%d")
    kmax = (now.hour * 60 + now.minute - 555) // 5 - 1          # last FINISHED bar (the forming bar is ignored)
    if kmax < 12:
        return 0
    paper_db()
    with LOCK:
        c = db()
        done = {r[0] for r in c.execute("SELECT sym FROM fnopaper WHERE day=?", (d_s,))}
        c.close()
    n = 0
    for sy, m in ls["models"].items():
        if sy in done:
            continue
        try:
            if (day - datetime.strptime(m["prevday"], "%Y-%m-%d").date()).days > 6:
                continue                                          # yesterday missing: skip this stock today
            arr = day_bars(m["id"], day)
            time.sleep(0.12)
            row = arr[:kmax + 1]
            if np.isnan(row[0]):
                continue
            row = np.where(np.isnan(row), 0, row)
            row = np.take_along_axis(row[None], np.maximum.accumulate(np.where(row == 0, 0, np.arange(len(row))))[None], axis=1)[0]
            row = np.concatenate([row, np.full(75 - len(row), row[-1])])
            X = fno_feats(np.stack([m["prev"], row]))[0][1]      # today's features for bars 12..63
            top = min(kmax, 63) - 12
            if top < 0:
                continue
            ratio = np.abs(((X[:top + 1] - m["mu"]) / m["sd"]) @ m["w"]) / m["thr"]
            hit = np.where(ratio >= SIG_MIN)[0]
            if not len(hit):
                continue
            j = int(hit[0])
            k = j + 12
            if k < kmax - 2:
                continue                                          # signal was long ago (service started late): do not chase
            side = "BUY" if (((X[j] - m["mu"]) / m["sd"]) @ m["w"]) > 0 else "SELL"
            t_in = f"{(555 + 5 * k + 5) // 60:02d}:{(555 + 5 * k + 5) % 60:02d}"
            tag = big_move_tag(m.get("dc", []), float(row[k]), last=1)
            t20 = "yes" if sy in ls.get("top20", set()) else ""
            with LOCK:
                c = db()
                c.execute("INSERT OR IGNORE INTO fnopaper(day,sym,t_in,side,entry,ratio,tag,top20) VALUES(?,?,?,?,?,?,?,?)",
                          (d_s, sy, t_in, side, float(row[k]), float(ratio[j]), tag, t20))
                c.commit()
                c.close()
            send_telegram(f"PAPER {side} {sy} at {t_in}, price {row[k]:,.2f}. Signal {ratio[j]:.1f}x"
                          f"{' (STRONG)' if ratio[j] >= STRONG else ''}. Paper trade, exit about 15:25."
                          + ("\n⭐ Top-20 stock (best past results of the model)" if t20 else "")
                          + (f"\n⚠ {tag}: the model was not built for such days." if tag else "") + " Research, not advice.")
            n += 1
        except Exception as e:
            ls["note"] = f"scan error {sy}: {str(e)[:100]}"
            if "401" in str(e) or "DH-906" in str(e):
                ls["note"] = "Dhan token rejected" + (" (automatic update will retry)" if AUTO_TOKEN else ": update DHAN_ACCESS_TOKEN in Render")
                return n
    ls["last_scan"] = f"{now:%H:%M} bar {kmax}, {n} new"
    return n


def live_close(now):
    """After the close: record each paper trade's exit (15:25 bar) and send a one-line summary."""
    paper_db()
    d_s = now.strftime("%Y-%m-%d")
    ls = live_state()
    with LOCK:
        c = db()
        op = c.execute("SELECT sym, side, entry FROM fnopaper WHERE day=? AND exit IS NULL", (d_s,)).fetchall()
        c.close()
    bps = []
    if not ls["ids"]:
        ls["ids"] = fno_ids()
    for sy, side, entry in op:
        try:
            arr = day_bars(ls["ids"][sy], now.date())
            time.sleep(0.12)
            ok = arr[~np.isnan(arr)]
            if not len(ok):
                ls["note"] = f"close: no bars for {sy}, will retry"
                print("close: no bars", sy, flush=True)
                continue
            bp = (1 if side == "BUY" else -1) * (ok[-1] / entry - 1) * 1e4
            with LOCK:
                c = db()
                c.execute("UPDATE fnopaper SET t_out=?, exit=?, bp=? WHERE day=? AND sym=?", ("15:25", float(ok[-1]), float(bp), d_s, sy))
                c.commit()
                c.close()
            bps.append(bp)
        except Exception as e:
            ls["note"] = f"close error {sy}: {str(e)[:100]}"
            print("close error", sy, e, flush=True)
    if bps:
        send_telegram(f"PAPER RESULTS today: {len(bps)} trades, average {np.mean(bps):+.1f} bp, best {max(bps):+.0f}, worst {min(bps):+.0f}. Research, not advice.")
    return len(op) - len(bps)                                     # trades still open


def live_loop():
    ls = live_state()
    while True:
        try:
            now = datetime.now(IST).replace(tzinfo=None)
            mnow, d_s = now.hour * 60 + now.minute, now.strftime("%Y-%m-%d")
            token_refresh()
            if now.weekday() < 5:
                if ls["fit_day"] != d_s and mnow >= 525 and CID and HAVE_TOKEN:      # from 08:45: top up history, then train
                    ls["fit_day"] = d_s
                    ls["busy"] = "topping up history..."
                    fno_job(10)
                    live_fit()
                    ls["top20_asof"], ls["top20"] = top20_load()
                if ls["models"] and 555 + 5 * 13 <= mnow < 14 * 60 + 40 and ((mnow - 555) % 5 > 0 or now.second >= 25):
                    kmax = (mnow - 555) // 5 - 1
                    if kmax > ls["scanned"] or ls.get("scanned_day") != d_s:
                        ls["scanned"], ls["scanned_day"] = kmax, d_s
                        live_scan(now)
                if mnow >= 15 * 60 + 31 and ls["closed"] != d_s and (mnow - ls.get("close_try", 0) >= 3):
                    ls["close_try"] = mnow
                    left = live_close(now)                                  # retry every 3 min until every exit is saved
                    if not left or mnow >= 18 * 60:
                        ls["closed"] = d_s
                if mnow >= 15 * 60 + 50 and ls["hist"] != d_s and CID and HAVE_TOKEN:
                    ls["hist"] = d_s
                    fno_job(5)
                if (mnow >= 15 * 60 + 55 and ls["hist"] == d_s and ls.get("mom") != d_s
                        and mnow - ls.get("mom_t", -99) >= 10 and mnow < 20 * 60):     # monthly momentum list
                    ls["mom_t"] = mnow
                    try:
                        if mom_step(now):
                            ls["mom"] = d_s
                    except Exception as e:
                        ls["note"] = f"monthly list error: {str(e)[:120]}"
                        ls["mom"] = d_s
                if (9 * 60 + 25 <= mnow < 11 * 60 and CID and HAVE_TOKEN and ls.get("swing_e_day") != d_s
                        and mnow - ls.get("swing_e", -99) >= 5):                    # weekly list: record entry prices
                    ls["swing_e"] = mnow
                    if swing_enter(now) == 0:
                        ls["swing_e_day"] = d_s
                if (now.weekday() == 4 and mnow >= 15 * 60 + 55 and ls["hist"] == d_s and ls.get("swing") != d_s
                        and mnow - ls.get("swing_t", -99) >= 10):                   # Friday: close last week's list, make the next
                    ls["swing_t"] = mnow
                    swing_exit(now)
                    ls["models"] = {}                                       # not needed until Monday's 08:45 training: free memory
                    gc.collect()
                    if swing_list(now):
                        ls["swing"] = d_s
            asof = ls.get("top20_asof") or top20_load()[0]
            ls["top20_asof"] = asof
            quiet = now.weekday() >= 5 or mnow >= 18 * 60 + 30 or mnow < 8 * 60
            if (quiet and (not asof or (now - datetime.strptime(asof, "%Y-%m-%d")).days >= 7)
                    and not hist_state().get("an_running") and ls.get("top20_try") != d_s):
                ls["top20_try"] = d_s                                     # at most one attempt a day
                top20_build()                                             # weekly, outside market hours
                ls["top20_asof"], ls["top20"] = top20_load()
        except Exception as e:
            ls["note"] = f"loop error: {str(e)[:120]}"
        time.sleep(20)


def ensure_live():
    ls = live_state()
    if not (CID and HAVE_TOKEN):
        return
    if ls["thread"] is None or not ls["thread"].is_alive():
        ls["thread"] = threading.Thread(target=live_loop, daemon=True)
        ls["thread"].start()


# ======================= Page =======================
st.set_page_config(page_title="F&O price-model alerts", page_icon="📈", layout="wide")
_hs = hist_state()
ensure_live()


@st.cache_resource(show_spinner=False)
def _tables_ready():
    """Once per server start: make sure both paper tables have the 'tag' column, and tag rows made before tagging existed."""
    paper_db()
    swing_db()
    mom_db()
    try:
        backfill_tags()
    except Exception:
        pass
    return True


_tables_ready()


@st.cache_data(ttl=86400, show_spinner=False)
def ids_cached():
    return fno_ids()


@st.cache_data(ttl=3600, show_spinner=False)
def sectors_cached():
    return sector_map()


TIMEFRAMES = {"5 min": 5, "15 min": 15, "30 min": 30, "1 hour": 60, "1 day": "D"}


@st.cache_data(ttl=120, show_spinner=False)
def range_5m(sid, from_s, to_s):
    """One stock's 5-min candles (open, high, low, close, volume) from Dhan for a date range (fetched when a chart is opened)."""
    d0, d1 = datetime.strptime(from_s, "%Y-%m-%d").date(), datetime.strptime(to_s, "%Y-%m-%d").date()
    rows, a = [], d0
    while a <= d1:
        b = min(a + timedelta(days=80), d1)
        body = {"securityId": sid, "exchangeSegment": "NSE_EQ", "instrument": "EQUITY", "interval": "5", "oi": False,
                "fromDate": a.strftime("%Y-%m-%d"), "toDate": (b + timedelta(days=1)).strftime("%Y-%m-%d")}
        j = hist_post(body, path="/charts/intraday")
        j = j.get("data") or j
        ts = j.get("timestamp") or []
        if ts:
            off = 315532800 if datetime.fromtimestamp(ts[0], IST).year < 2020 else 0
            vol = j.get("volume") or [0] * len(ts)
            for i, t_ in enumerate(ts):
                x = datetime.fromtimestamp(t_ + off, IST).replace(tzinfo=None)
                if a <= x.date() <= b and 555 <= x.hour * 60 + x.minute < 930:
                    rows.append((x, j["open"][i], j["high"][i], j["low"][i], j["close"][i], vol[i]))
        a = b + timedelta(days=1)
    df = pd.DataFrame(rows, columns=["dt", "o", "h", "l", "c", "v"])
    for k in ("o", "h", "l", "c", "v"):
        df[k] = pd.to_numeric(df[k], errors="coerce")
    df["v"] = df.v.fillna(0)
    df = df.dropna(subset=["o", "h", "l", "c"])
    return df.drop_duplicates("dt").sort_values("dt").reset_index(drop=True)


def bar_key(ts, tf):
    """Which candle (of timeframe tf) a 5-min bar starting at ts belongs to, as sortable text."""
    if tf == "D":
        return ts.strftime("%Y-%m-%d")
    m = (ts.hour * 60 + ts.minute - 555) // tf * tf + 555
    return f"{ts:%Y-%m-%d} {m // 60:02d}:{m % 60:02d}"


def resample(df, tf):
    k = df.dt.map(lambda x: bar_key(x, tf))
    out = df.groupby(k, sort=True).agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), v=("v", "sum")).reset_index(names="key")
    multi = df.dt.dt.date.nunique() > 1
    out["lbl"] = out.key.str[5:10] if tf == "D" else (out.key.str[5:] if multi else out.key.str[11:])
    out["lbl"] = out.lbl.str.replace("-", "/", regex=False)
    return out


def candles(out, marks, hline=None):
    """Candlestick (no gaps for nights or weekends) + volume. marks: list of dicts with key, p, text, shape."""
    import altair as alt
    out = out.copy()
    out["dir"] = np.where(out.c >= out.o, "up", "down")
    col = alt.Color("dir:N", scale=alt.Scale(domain=["up", "down"], range=["#16a34a", "#dc2626"]), legend=None)
    x = alt.X("lbl:O", sort=list(out.lbl), title=None, axis=alt.Axis(labelOverlap="greedy", labelAngle=0 if len(out) <= 30 else -40))
    tip = [alt.Tooltip("lbl:O", title="Bar"), alt.Tooltip("o:Q", title="Open", format=",.2f"), alt.Tooltip("h:Q", title="High", format=",.2f"),
           alt.Tooltip("l:Q", title="Low", format=",.2f"), alt.Tooltip("c:Q", title="Close", format=",.2f"), alt.Tooltip("v:Q", title="Volume", format=",.0f")]
    base = alt.Chart(out).encode(x=x)
    layers = [base.mark_rule().encode(y=alt.Y("l:Q", scale=alt.Scale(zero=False), title=None), y2="h:Q", color=col, tooltip=tip),
              base.mark_bar().encode(y="o:Q", y2="c:Q", color=col, tooltip=tip)]
    if hline:
        layers.append(alt.Chart(pd.DataFrame({"p": [float(hline)]})).mark_rule(strokeDash=[4, 4], color="#2563eb").encode(y="p:Q"))
    lab = dict(zip(out.key, out.lbl))
    mk = [{"lbl": lab[m["key"]], "p": float(m["p"]), "text": m["text"], "sh": m["shape"]} for m in marks if m["key"] in lab and pd.notna(m["p"])]
    if mk:
        m = alt.Chart(pd.DataFrame(mk)).encode(x=x, y="p:Q")
        layers += [m.mark_point(filled=True, size=170, color="#2563eb", opacity=1).encode(shape=alt.Shape("sh:N", scale=None)),
                   m.mark_text(dy=-16, fontWeight="bold", color="#2563eb").encode(text="text:N")]
    price = alt.layer(*layers).properties(height=340)
    vol = (alt.Chart(out).mark_bar(opacity=0.6)                               # no date labels here: they squeezed the bars flat
           .encode(x=alt.X("lbl:O", sort=list(out.lbl), axis=None), y=alt.Y("v:Q", title="Volume", axis=alt.Axis(format="~s", tickCount=3)),
                   color=col, tooltip=tip).properties(height=170))
    return price, vol


def show_candles(out, marks, hline=None):
    pch, vch = candles(out, marks, hline)
    st.altair_chart(pch, use_container_width=True)
    if out.v.sum() > 0:
        st.altair_chart(vch, use_container_width=True)
    else:
        st.caption("No volume data returned for this range.")


def _color_bp(v):
    """Green for a gain, red for a loss. Works on numbers and on already formatted text like '+12.3'."""
    try:
        x = float(str(v).replace(",", "").replace("x", ""))
    except ValueError:
        return ""
    if pd.isna(x) or x == 0:
        return ""
    return "color: #16a34a; font-weight: 600" if x > 0 else "color: #dc2626; font-weight: 600"


def txt(s, f, empty="-"):
    """Numbers to text so empty cells show '-' (Streamlit shows 'None' for empty number cells)."""
    return pd.to_numeric(s, errors="coerce").map(lambda v: empty if pd.isna(v) else f.format(v))


def read_table(sql, args=()):
    try:
        with LOCK:
            c = db()
            t = pd.read_sql(sql, c, params=args)
            c.close()
        return t
    except Exception:
        return pd.DataFrame()


st.title("📈 F&O price-model alerts")
st.caption("Paper trading only, no real orders. Intraday alerts on every F&O stock plus a weekly market-neutral swing list. Research, not advice.")
if not (CID and HAVE_TOKEN):
    st.error("Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN in Render (Environment tab), then redeploy.")


def _version():
    """A cheap fingerprint of everything the page shows; it changes when a trade, exit, scan or weekly list changes."""
    ls = live_state()
    try:
        with LOCK:
            c = db()
            a = c.execute("SELECT COUNT(*), COUNT(bp) FROM fnopaper").fetchone()
            try:
                b = c.execute("SELECT COUNT(*), COUNT(entry), COUNT(bp) FROM swingpaper").fetchone()
                b = b + c.execute("SELECT COUNT(*), COUNT(entry), COUNT(bp) FROM mompaper").fetchone()
            except Exception:
                b = ()
            c.close()
    except Exception:
        a, b = (), ()
    h = hist_state()
    return (a, b, ls["last_scan"], ls["note"], ls["busy"], ls["thread"] is not None and ls["thread"].is_alive(),
            h["running"], h["msg"].split(" (")[0] if h["running"] else h["msg"])


@st.fragment(run_every=60)
def auto_refresh():
    """The only timer on the page: once a minute, reload the page if anything new happened (selections are kept)."""
    v = _version()
    if st.session_state.get("_ver") is None:
        st.session_state["_ver"] = v
    elif st.session_state["_ver"] != v:
        st.session_state["_ver"] = v
        st.rerun()


auto_refresh()
@st.cache_resource
def _drop_n500d():
    """The Nifty 500 research download was removed: free its space once (no-op when the table does not exist)."""
    try:
        with LOCK:
            c = sqlite3.connect(DB, check_same_thread=False, timeout=30)
            had = c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='n500d'").fetchone()
            if had:
                c.execute("DROP TABLE n500d")
                c.commit()
                c.execute("VACUUM")
            c.close()
    except Exception as e:
        print("n500d cleanup:", e)
    return True


_drop_n500d()
tab1, tab2, tab4, tab5, tab6, tab7, tab3 = st.tabs(["Intraday alerts", "Weekly swing list", "Monthly momentum", "BTST losers", "Momentum test", "Pattern finder", "Settings & data"])


@st.fragment
def intraday_tab():
    ls = live_state()
    alive = ls["thread"] is not None and ls["thread"].is_alive()
    st.caption(f"{'🟢 Worker running' if alive else '🔴 Worker stopped: reload this page'}  ·  {ls['note']} {ls['busy']}  ·  "
               f"Last scan: {ls['last_scan'] or 'none yet'}  ·  signal at least {SIG_MIN}x, scans 10:20-14:40, exit 15:25")
    t = read_table("SELECT * FROM fnopaper ORDER BY day DESC, t_in")
    if t.empty:
        st.info("No paper trades yet. Alerts start after 10:20 on a market day.")
        return
    if "top20" not in t:
        t = t.assign(top20="")
    dn = t[t.bp.notna()]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Closed trades", f"{len(dn)}")
    c2.metric("Trading days", f"{dn.day.nunique()}")
    c3.metric("Win rate", f"{(dn.bp > 0).mean() * 100:.0f}%" if len(dn) else "-")
    c4.metric("Average per trade", f"{dn.bp.mean():+.1f} bp" if len(dn) else "-")
    c5.metric("After 10 bp cost", f"{dn.bp.mean() - 10:+.1f} bp" if len(dn) else "-")
    if len(dn):
        bg = dn.tag.fillna("") != ""
        st.caption(f"Normal trades: {int((~bg).sum())}, average {dn[~bg].bp.mean() if (~bg).any() else float('nan'):+.1f} bp  ·  "
                   f"⚠ after a big move: {int(bg.sum())}, average {dn[bg].bp.mean() if bg.any() else float('nan'):+.1f} bp "
                   f"(a move over {BIG_SIGMA:g}x the stock's normal daily move, e.g. results day)")
        t2 = dn.top20.fillna("") == "yes"
        asof = ls.get("top20_asof") or top20_load()[0]
        st.caption(f"⭐ Top-20 stocks: {int(t2.sum())} trades" + (f", {(dn[t2].bp > 0).mean() * 100:.0f}% right, average "
                   f"{dn[t2].bp.mean():+.1f} bp" if t2.any() else "") + f"  ·  other stocks: {int((~t2).sum())} trades"
                   + (f", average {dn[~t2].bp.mean():+.1f} bp" if (~t2).any() else "")
                   + f"  ·  list {'as of ' + asof if asof else 'not built yet (builds automatically after 18:30 or at the weekend)'}"
                   ". Tag only: the alert rule is unchanged.")
    days = list(dict.fromkeys(t.day))
    dsel = st.selectbox("Day", days, index=0, key="i_day")
    d = t[t.day == dsel].copy()
    sm = sectors_cached()
    tg = d.tag.fillna("")
    show = pd.DataFrame({"Time": d.t_in, "Stock": d.sym + np.where(d.top20.fillna("") == "yes", " ⭐", "") + np.where(tg != "", " ⚠", ""), "Sector": d.sym.map(sm).fillna(""), "Side": d.side,
                         "Entry": txt(d.entry, "{:,.2f}"), "Strength": txt(d.ratio, "{:.1f}x"), "Exit": txt(d.exit, "{:,.2f}", "open"),
                         "Result (bp)": txt(d.bp, "{:+.1f}", "open"), "Note": tg.str.replace("after big move: ", "big move: ", regex=False)})
    sty = (show.style
           .map(_color_bp, subset=["Result (bp)"])
           .map(lambda v: "color: #16a34a" if v == "BUY" else "color: #dc2626", subset=["Side"]))
    st.dataframe(sty, hide_index=True, use_container_width=True)
    if d.bp.notna().any():
        st.caption(f"{dsel}: {int(d.bp.notna().sum())} closed, average {d.bp.mean():+.1f} bp, right {(d.bp.dropna() > 0).mean() * 100:.0f}%")
    cc1, cc2 = st.columns([2, 3])
    sym = cc1.selectbox("Candle chart", list(d.sym), key="i_sym")
    tfn = cc2.radio("Timeframe", ["5 min", "15 min", "30 min"], horizontal=True, key="i_tf")
    r = d[d.sym == sym].iloc[0]
    try:
        ids = ls["ids"] or ids_cached()
        raw = range_5m(ids[sym], dsel, dsel)
        if raw.empty:
            st.caption("No candles returned for this day yet.")
        else:
            tf = TIMEFRAMES[tfn]
            out = resample(raw, tf)
            ent = datetime.strptime(f"{dsel} {r.t_in}", "%Y-%m-%d %H:%M") - timedelta(minutes=5)   # the bar that closed at the entry time
            marks = [{"key": bar_key(ent, tf), "p": r.entry, "text": f"{r.side} {r.entry:,.2f}", "shape": "triangle-up" if r.side == "BUY" else "triangle-down"},
                     {"key": out.key.iloc[-1], "p": r.exit, "text": f"EXIT {r.exit:,.2f}" if pd.notna(r.exit) else "", "shape": "square"}]
            show_candles(out, marks, r.entry)
            st.caption(f"{sym}: {r.side} at {r.t_in} ({r.entry:,.2f}), signal {r.ratio:.1f}x"
                       + (f", exit 15:25 at {r.exit:,.2f} = {r.bp:+.1f} bp" if pd.notna(r.bp) else ", still open")
                       + (f"  ·  ⚠ {r.tag}" if isinstance(r.tag, str) and r.tag else ""))
    except Exception as e:
        st.caption(f"Chart not available: {str(e)[:150]}")
    with st.expander("History by day"):
        if len(dn):
            g = dn.groupby("day").agg(trades=("bp", "size"), right=("bp", lambda x: f"{(x > 0).mean() * 100:.0f}%"), avg_bp=("bp", "mean"),
                                      best=("bp", "max"), worst=("bp", "min")).sort_index(ascending=False).reset_index()
            st.dataframe(g.style.format({"avg_bp": "{:+.1f}", "best": "{:+.0f}", "worst": "{:+.0f}"}).map(_color_bp, subset=["avg_bp"]),
                         hide_index=True, use_container_width=True)
        st.download_button("Download all intraday paper trades (CSV)", t.to_csv(index=False), "intraday_paper.csv", "text/csv")


@st.fragment
def swing_tab():
    st.caption("Every Friday after 15:50 the market-neutral model ranks all F&O stocks: long the top 10, short the bottom 10. "
               "Entry next trading morning 09:20, exit the following Friday close. Telegram sends the list and the result.")
    swing_db()
    t = read_table("SELECT * FROM swingpaper ORDER BY wk_day DESC, side, sym")
    if t.empty:
        st.info("No weekly list yet. The first one is made on Friday after 15:50 (or use Settings & data > Make the weekly list now).")
        return
    dn = t[t.bp.notna()]
    wk = dn.groupby("wk_day").bp.mean()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Finished weeks", f"{len(wk)}")
    c2.metric("Average per trade", f"{dn.bp.mean():+.1f} bp" if len(dn) else "-")
    c3.metric("Weeks positive", f"{(wk > 0).mean() * 100:.0f}%" if len(wk) else "-")
    c4.metric("After 10 bp cost", f"{dn.bp.mean() - 10:+.1f} bp" if len(dn) else "-")
    weeks = list(dict.fromkeys(t.wk_day))
    wsel = st.selectbox("List decided on", weeks, index=0, key="s_wk")
    w = t[t.wk_day == wsel]
    sm = sectors_cached()
    cl, cs = st.columns(2)
    for col, side, ttl in ((cl, "BUY", "Long (buy)"), (cs, "SELL", "Short (sell)")):
        x = w[w.side == side]
        show = pd.DataFrame({"Stock": x.sym + np.where(x.tag.fillna("") != "", " ⚠", ""), "Sector": x.sym.map(sm).fillna(""),
                             "Entry": txt(x.entry, "{:,.2f}"),
                             "Exit": txt(x.exit, "{:,.2f}"), "Result (bp)": txt(x.bp, "{:+.1f}")})
        col.markdown(f"**{ttl}**")
        col.dataframe(show.style.map(_color_bp, subset=["Result (bp)"]), hide_index=True, use_container_width=True)
    for _, rr in w[w.tag.fillna("") != ""].iterrows():
        st.caption(f"⚠ {rr.sym} ({'long' if rr.side == 'BUY' else 'short'}): {rr.tag}. The model only sees prices, not results or news.")
    if w.bp.notna().any():
        st.caption(f"Week of {wsel}: per trade {w.bp.mean():+.1f} bp (long {w[w.side == 'BUY'].bp.mean():+.1f}, short {w[w.side == 'SELL'].bp.mean():+.1f})")
    elif w.entry.notna().any():
        st.caption("Open: entered, exits at next Friday's close.")
    else:
        st.caption("Waiting for entry at the next trading morning 09:20.")
    st.markdown("**Candle chart**")
    w1, w2, w3 = st.columns([2, 4, 3])
    sym = w1.selectbox("Stock", list(w.sym), key="s_sym", format_func=lambda s_: f"{s_} ({'long' if (w.side[w.sym == s_] == 'BUY').any() else 'short'})")
    tfn = w2.radio("Timeframe", list(TIMEFRAMES), index=3, horizontal=True, key="s_tf")
    back = w3.select_slider("Days before the decision", [5, 10, 20, 40, 60, 90], value=10, key="s_back")
    r = w[w.sym == sym].iloc[0]
    try:
        ids = live_state()["ids"] or ids_cached()
        d0 = datetime.strptime(wsel, "%Y-%m-%d").date() - timedelta(days=back)
        d1 = datetime.strptime(r.exit_day, "%Y-%m-%d").date() if isinstance(r.exit_day, str) else datetime.now(IST).date()
        raw = range_5m(ids[sym], d0.strftime("%Y-%m-%d"), d1.strftime("%Y-%m-%d"))
        if raw.empty:
            st.caption("No candles returned.")
        else:
            tf = TIMEFRAMES[tfn]
            out = resample(raw, tf)
            day_last = lambda ds: bar_key(raw[raw.dt.dt.strftime("%Y-%m-%d") == ds].dt.max(), tf) if (raw.dt.dt.strftime("%Y-%m-%d") == ds).any() else ""
            day_first = lambda ds: bar_key(raw[raw.dt.dt.strftime("%Y-%m-%d") == ds].dt.min(), tf) if (raw.dt.dt.strftime("%Y-%m-%d") == ds).any() else ""
            ent, ext = pd.to_numeric(r.entry, errors="coerce"), pd.to_numeric(r.exit, errors="coerce")
            marks = [{"key": day_last(wsel), "p": r.ref, "text": "DECIDED", "shape": "circle"}]
            if pd.notna(ent):
                marks.append({"key": day_first(r.entry_day), "p": ent, "text": f"{r.side} {ent:,.2f}", "shape": "triangle-up" if r.side == "BUY" else "triangle-down"})
            if pd.notna(ext):
                marks.append({"key": day_last(r.exit_day), "p": ext, "text": f"EXIT {ext:,.2f}", "shape": "square"})
            show_candles(out, marks, ent if pd.notna(ent) else None)
            if pd.notna(ext):
                st.caption(f"{sym}: {r.side} {ent:,.2f} on {r.entry_day}, exit {ext:,.2f} on {r.exit_day} = {r.bp:+.1f} bp")
            elif pd.notna(ent):
                now_bp = (1 if r.side == "BUY" else -1) * (out.c.iloc[-1] / ent - 1) * 1e4
                st.caption(f"{sym}: {r.side} {ent:,.2f} on {r.entry_day}, open. Now {out.c.iloc[-1]:,.2f} = {now_bp:+.1f} bp so far")
            else:
                st.caption(f"{sym}: decided {wsel} at close {r.ref:,.2f}; entry at the next trading morning 09:20")
    except Exception as e:
        st.caption(f"Chart not available: {str(e)[:150]}")
    with st.expander("History by week"):
        if len(dn):
            g = dn.groupby("wk_day").apply(lambda x: pd.Series({"trades": len(x), "per_trade_bp": x.bp.mean(),
                                                                "long_bp": x[x.side == "BUY"].bp.mean(), "short_bp": x[x.side == "SELL"].bp.mean()}))
            st.dataframe(g.sort_index(ascending=False).reset_index().style.format({"trades": "{:.0f}", "per_trade_bp": "{:+.1f}", "long_bp": "{:+.1f}", "short_bp": "{:+.1f}"})
                         .map(_color_bp, subset=["per_trade_bp"]), hide_index=True, use_container_width=True)
        st.download_button("Download all weekly paper trades (CSV)", t.to_csv(index=False), "weekly_paper.csv", "text/csv")


@st.fragment
def momentum_tab():
    st.caption(f"Last trading day of each month after 15:50: rank all F&O stocks by their return from 12 months ago to 1 month ago "
               f"and list the top {MOM_TOP}. Entry next trading day 09:20 (equal amounts), exit the first trading day of the next "
               "month 09:20. Compared with holding all F&O stocks equally. Backtest of the top 20: +141 bp a month over the market after costs, "
               "t-stat 2.5 (2023-2026). Top 10 backtest (45 months): +162 bp a month over the market (t 2.25), but about -48 bp in 2025 and "
               "the picks move about 1.5x the market. Judge after about 6 months. Paper only, virtual money.")
    v1, v2 = st.columns(2)
    topn = v1.radio("Track", ["Top 10", "Top 20"], horizontal=True, key="m_topn")
    NTOP = 10 if topn == "Top 10" else 20
    cap = v2.number_input("Virtual money (₹)", min_value=100000, max_value=100000000, value=1000000, step=100000, key="m_cap",
                          help="Split equally across the stocks. Shares are whole numbers, so a little cash is left over.")
    mom_db()
    t = read_table("SELECT * FROM mompaper ORDER BY mon_day DESC, rnk")
    stt = read_table("SELECT * FROM momstat ORDER BY mon_day DESC")
    if t.empty:
        st.info("No monthly list yet. The first one is made on the last trading day of the month after 15:50 "
                "(Settings & data has a preview of today's ranking).")
        return
    done = t[(t.rnk <= NTOP) & t.bp.notna()]
    lbn = done.groupby("mon_day").bp.mean()
    mk = stt.set_index("mon_day").mkt_bp.reindex(lbn.index)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Finished months", f"{len(lbn)}")
    c2.metric(f"{topn}, average month", f"{lbn.mean():+.0f} bp" if len(lbn) else "-")
    c3.metric("All F&O stocks", f"{mk.mean():+.0f} bp" if len(lbn) else "-")
    c4.metric("Difference", f"{(lbn - mk).mean():+.0f} bp" if len(lbn) else "-")
    mons = list(dict.fromkeys(t.mon_day))
    msel = st.selectbox("List decided on", mons, index=0, key="m_mon")
    w = t[(t.mon_day == msel) & (t.rnk <= NTOP)].copy()
    sm = sectors_cached()
    amt = cap / max(len(w), 1)
    px = w.entry.fillna(w.ref)                                        # entry price once recorded, else the last close
    qty = np.floor(amt / px).where(px > 0, 0)
    w["qty"], w["inv"] = qty, qty * px
    w["pnl"] = qty * (w.exit - w.entry)
    show = pd.DataFrame({"#": w.rnk, "Stock": w.sym, "Sector": w.sym.map(sm).fillna(""), "12-1 return": txt(w.score * 100, "{:+.0f}%"),
                         "Amount (₹)": txt(pd.Series(amt, index=w.index), "{:,.0f}"), "Shares": txt(w.qty, "{:,.0f}"),
                         "Entry": txt(w.entry, "{:,.2f}"), "Exit": txt(w.exit, "{:,.2f}"), "Result (bp)": txt(w.bp, "{:+.0f}"),
                         "P&L (₹)": txt(w.pnl.where(w.exit.notna()), "{:+,.0f}")})
    st.dataframe(show.style.map(_color_bp, subset=["Result (bp)"]), hide_index=True, use_container_width=True)
    st.caption(f"Plan: {len(w)} stocks x ₹{amt:,.0f} each. Shares use the entry price once recorded, otherwise the last close "
               f"(buy at the next trading day 09:20). Invested ₹{w.inv.sum():,.0f}"
               + (f"; month P&L ₹{w.pnl.sum():+,.0f} ({w.pnl.sum() / cap * 100:+.2f}% of ₹{cap:,.0f}), before costs." if w.exit.notna().all() and len(w) else "."))
    nt = w.note.dropna()
    if len(nt) and nt.iloc[0]:
        st.caption(f"Note: {nt.iloc[0]}")
    s_ = stt[stt.mon_day == msel]
    if len(s_) and msel in lbn.index:
        r = s_.iloc[0]
        st.caption(f"{r.entry_day} to {r.exit_day}: {topn.lower()} {lbn[msel]:+.0f} bp, all F&O stocks {r.mkt_bp:+.0f} bp, "
                   f"difference {lbn[msel] - r.mkt_bp:+.0f} bp (before costs)")
    elif w.entry.notna().any():
        st.caption(f"Open since {w.entry_day.dropna().iloc[0]}; exits at the first trading day of next month 09:20.")
    else:
        st.caption("Waiting for entry at the next trading day 09:20 (recorded after 15:50 that day).")
    with st.expander("History by month"):
        if len(stt):
            s2 = stt[stt.mon_day.isin(lbn.index)].copy()
            s2["lb"] = s2.mon_day.map(lbn)
            g = pd.DataFrame({"List of": s2.mon_day, "From": s2.entry_day, "To": s2.exit_day, f"{topn} (bp)": s2.lb,
                              "Market (bp)": s2.mkt_bp, "Difference (bp)": s2.lb - s2.mkt_bp,
                              "P&L (₹)": s2.lb / 1e4 * cap})
            st.dataframe(g.style.format({f"{topn} (bp)": "{:+.0f}", "Market (bp)": "{:+.0f}", "Difference (bp)": "{:+.0f}", "P&L (₹)": "{:+,.0f}"})
                         .map(_color_bp, subset=["Difference (bp)"]), hide_index=True, use_container_width=True)
        st.download_button("Download all monthly paper trades (CSV)", t.to_csv(index=False), "monthly_momentum_paper.csv", "text/csv")


@st.cache_data(ttl=600, show_spinner=False)
def data_check():
    with LOCK:
        c = db()
        a = c.execute("SELECT COUNT(*), COUNT(DISTINCT sym), MIN(day), MAX(day) FROM fnod").fetchone()
        try:
            b = c.execute("SELECT COUNT(*), MAX(day) FROM fnov").fetchone()
        except Exception:
            b = (0, "-")
        c.close()
    return a, b


def download_status():
    if _hs["running"] or _hs["msg"]:
        st.caption(f"{'Running' if _hs['running'] else 'Idle'} - {_hs['msg'] or 'not started'} - {_hs['rows']:,} stock-days saved")
        for e in _hs["errs"]:
            st.caption("note: " + e)


def settings_tab():
    try:
        a, b = data_check()
        sm = sectors_cached()
        st.markdown(f"**Stored history:** {a[0]:,} stock-days of 5-min prices for {a[1]} stocks ({a[2]} to {a[3]}); "
                    f"high/low/volume {b[0]:,} stock-days (latest {b[1]}). Sector list: {len(sm)} stocks.")
    except Exception as e:
        st.caption(f"Data check failed: {e}")
    cur = tg_on()
    new = st.toggle("Telegram alerts", value=cur, key="tg_switch",
                    help="Off: no Telegram messages for intraday alerts, results, the weekly list or the monthly list. "
                         "Paper trades are still recorded on this page. Token problems are always sent.")
    if new != cur:
        tg_set(new)
        st.toast("Telegram alerts switched " + ("on" if new else "off"))
    st.caption("Telegram alerts are " + ("ON." if new else "OFF: trades are still recorded here, only the messages stop."))
    st.caption("Daily routine (automatic): 08:45 top up history and train; 10:20-14:40 scan; 15:31 close intraday trades; "
               "15:50 save the day (F&O now trades to 15:45); Friday 15:55 close last week's list and make the new one. " + ("The Dhan token updates itself (PIN + TOTP). " if AUTO_TOKEN else "Keep DHAN_ACCESS_TOKEN fresh every morning. ") + (token_state()["msg"] or ""))
    b1, b2, b3 = st.columns(3)
    if b1.button("Send test Telegram", use_container_width=True):
        ok, info = send_telegram("Test from F&O price-model alerts: Telegram works.", force=True)
        if ok:
            st.success("Test sent")
        else:
            st.error(f"Failed: {info}")
    if b2.button("Close today's open intraday trades (after 15:30)", use_container_width=True):
        left = live_close(datetime.now(IST).replace(tzinfo=None))
        st.info(f"Done. Still open: {left}. {live_state()['note']}")
    if b3.button("Make the weekly list now (latest stored day)", use_container_width=True):
        with st.spinner("Ranking all stocks..."):
            try:
                ok = swing_list(datetime.now(IST).replace(tzinfo=None), require_today=False)
                st.info(f"{'Saved' if ok else 'Not saved'}: {live_state()['note']}")
            except Exception as e:
                st.error(f"Failed: {e}")
    if st.button("Refresh Dhan token now", use_container_width=True,
                 help="Generates a new Dhan token (needs DHAN_PIN and DHAN_TOTP_SECRET in Render). Use it when downloads say Invalid Token."):
        token_state()["tried"] = 0.0
        token_refresh(force=True)
        st.info(token_state()["msg"] or "No change.")
    if st.button("Preview today's momentum top 20 (not saved)", use_container_width=True):
        try:
            d0, sc, _ = mom_rank()
            st.code(f"Ranking on data of {d0} ({len(sc)} stocks):\n" + "\n".join(
                f"{k:>2}. {sy:<12} {v * 100:+.0f}%" for k, (sy, v) in enumerate(sc.head(MOM_TOP).items(), 1)), language=None)
        except Exception as e:
            st.error(f"Preview failed: {e}")
    with st.expander("Repair history (only if data is missing)"):
        dd = st.number_input("Days back (calendar)", 30, 1800, 30, step=30, help="Already saved days are skipped. Run after 15:30.")
        if st.button("Download missing 5-min history", disabled=_hs["running"]):
            threading.Thread(target=fno_job, args=(int(dd),), daemon=True).start()
            _hs["msg"] = "starting..."
            _hs["running"] = True
        download_status()


@st.cache_data(ttl=3600, show_spinner=False)
def _btst_panel():
    """Stored 5-min closes and traded value of every F&O stock, cut down to the few bars the backtest needs (see btst.py)."""
    import btst
    with LOCK:
        c = db()
        syms = [r[0] for r in c.execute("SELECT sym FROM fnod GROUP BY sym HAVING COUNT(*) >= 200 ORDER BY sym")]
        c.close()
    data = {}
    for sy in syms:
        with LOCK:
            c = db()
            rows = c.execute("SELECT day, b FROM fnod WHERE sym=? ORDER BY day", (sy,)).fetchall()
            try:
                vol = dict(c.execute("SELECT day, b FROM fnov WHERE sym=?", (sy,)).fetchall())
            except Exception:
                vol = {}
            c.close()
        d = {}
        for day, b in rows:
            v = vol.get(day)
            d[day] = btst.extract(np.frombuffer(b, np.float32), np.frombuffer(v, np.float32).reshape(3, 75)[2] if v else None)
        data[sy] = d
    days, sy_, X = btst.build_panel(data)
    cl = btst.LAST_CONT
    cnt = {}
    for v in data.values():
        for d, a in v.items():
            cnt[d] = cnt.get(d, 0) + int(np.isfinite(a[cl]))
    cnt = pd.Series(cnt).sort_index()
    cov = cnt.groupby(cnt.index.str[:7]).mean().round(0).tail(8)       # stocks with data per day, monthly average
    return days, sy_, X, cov


@st.cache_data(ttl=3600, show_spinner=False)
def _btst_run(min_drop, entry, liq_top, slip):
    import btst
    days, syms, X, cov = _btst_panel()
    return btst.report(days, syms, X, min_drop_bp=min_drop, entry=entry, liq_top=liq_top, slip_bp=slip), days, len(syms), cov


@st.fragment
def btst_tab():
    import btst
    st.caption("BTST test on every F&O stock with stored history: each day take the stocks that fell the most from 14:00 to the 15:30 close, "
               "buy at the close, sell the next trading day. Gap = next-day price at 09:20 (the first 5-minute close; the exact 09:15 print "
               "is not stored) against the previous close. 'Excess' = the picks minus the average of all F&O stocks that day, so a "
               "market-wide gap does not count. Splits and bonuses (moves over 25%) are dropped. Cash BTST costs about "
               f"{btst.COST_DELIVERY:.0f} bp round trip (STT on both sides), futures about {btst.COST_FUTURES:.0f} bp. Research, not advice.")
    c1, c2 = st.columns(2)
    drop = c1.selectbox("Only picks that fell at least (bp)", [0, 50, 100, 200, 300], index=0, key="btst_drop",
                        help="Fall from 14:00 to the entry time")
    entry = c2.selectbox("Buy at", list(btst.ENTRIES), index=2, key="btst_entry",
                         help="15:30 is the closing price; 15:15 and 15:25 are what you could actually buy a little earlier. "
                              "The fall is measured from 14:00 to this time.")
    c3, c4 = st.columns(2)
    liq = c3.selectbox("Stocks allowed", ["All F&O", "100 most liquid", "50 most liquid"], index=0, key="btst_liq",
                       help="Liquidity = average traded value of the previous 20 days. Thin stocks have wide spreads that the cost "
                            "numbers do not include.")
    slip = c4.selectbox("Extra slippage (bp per round trip)", [0, 5, 10, 15, 25], index=0, key="btst_slip",
                        help="Added on top of the 25 bp cash / 4 bp futures costs")
    liq_top = {"All F&O": 0, "100 most liquid": 100, "50 most liquid": 50}[liq]
    go = st.button("Run backtest", key="btst_go")
    if go:                                                  # a fresh press re-reads the stored history (results are cached for an hour otherwise)
        _btst_panel.clear()
        _btst_run.clear()
    if go or st.session_state.get("btst_ran"):
        st.session_state["btst_ran"] = True
        try:
            with st.spinner("Reading the stored history and testing..."):
                r, days, ns, cov = _btst_run(int(drop), entry, liq_top, float(slip))
        except Exception as e:
            st.error(f"Backtest failed: {e}")
            return
        if "by_n" not in r:
            st.info("No qualifying days with these settings, or not enough stored history yet (Settings & data has 'Download missing 5-min history').")
            return
        st.caption(f"{ns} stocks, {len(days)} trading days ({days[0]} to {days[-1]}). Stocks with data per day, by month: "
                   + ", ".join(f"{m} {int(v)}" for m, v in cov.items())
                   + f". Days with fewer than half of the {ns} stocks are left out, so a month far below {ns} means its history is incomplete.")
        sty = lambda d, cols: d.style.map(_color_bp, subset=[c for c in cols if c in d.columns])
        cols = ["excess bp", "net cash bp", "net futures bp", "avg bp", "market bp"]
        st.markdown("##### Losers and gainers of the last 1.5 hours, next-day open")
        st.dataframe(sty(r["by_n"], cols), hide_index=True, use_container_width=True)
        st.markdown("##### Worst 5 losers: when to sell")
        st.dataframe(sty(r["by_exit"], cols), hide_index=True, use_container_width=True)
        if "by_drop" in r:
            st.markdown("##### Worst 5 losers: by how far they fell")
            st.dataframe(sty(r["by_drop"], cols), hide_index=True, use_container_width=True)
        if "by_regime" in r:
            st.markdown("##### Worst 5 losers: before vs after the closing auction (3 Aug 2026)")
            st.caption("From 3 Aug F&O stocks stop continuous trading at 15:15, so every entry is the 15:15 price and 'next close' is the 15:15 price too. "
                       "For a like-for-like comparison buy at 15:15.")
            st.dataframe(sty(r["by_regime"], cols), hide_index=True, use_container_width=True)
        if "by_spike" in r and len(r["by_spike"]):
            st.markdown("##### Worst 5 losers: by volume in the last 1.5 hours")
            st.caption("Late-session traded value (14:05 to 15:15) divided by the same window's average over the previous 20 days. One test only: did high-volume falls bounce more?")
            st.dataframe(sty(r["by_spike"], cols), hide_index=True, use_container_width=True)
        st.markdown("##### Worst 5 losers: by year")
        st.dataframe(sty(r["by_year"], cols), hide_index=True, use_container_width=True)
        p, m = r["picks"], r["market"]
        l5 = p[(p.side == "losers") & (p["rank"] <= 5)]
        if len(l5):
            ex = (l5.groupby("day")["open (09:20)"].mean() - m["open (09:20)"].reindex(l5.day.unique())).dropna()
            st.line_chart(ex.cumsum().rename("cumulative excess gap, worst-5 losers (bp, before cost)"))
        st.download_button("Download all picks (CSV)", p.to_csv(index=False), "btst_picks.csv", "text/csv", key="btst_dl")
        st.caption("Read 'net cash bp' / 'net futures bp' (average gap minus cost) and 't (excess)': a t-stat near 2 or more in BOTH years "
                   "of the table is needed before this means anything. Overnight gaps also carry news and market risk the data cannot show.")


@st.cache_data(ttl=3600, show_spinner=False)
def _wm_panel():
    """Daily open (09:20 bar), close (last stored bar) and traded value of every F&O stock from the stored 5-min history."""
    import wmom
    with LOCK:
        c = db()
        syms = [r[0] for r in c.execute("SELECT sym FROM fnod GROUP BY sym HAVING COUNT(*) >= 200 ORDER BY sym")]
        c.close()
    data = {}
    for sy in syms:
        with LOCK:
            c = db()
            rows = c.execute("SELECT day, b FROM fnod WHERE sym=? ORDER BY day", (sy,)).fetchall()
            try:
                vol = dict(c.execute("SELECT day, b FROM fnov WHERE sym=?", (sy,)).fetchall())
            except Exception:
                vol = {}
            c.close()
        dd, oo, cc, tt = [], [], [], []
        for day, b in rows:
            x = np.frombuffer(b, np.float32).astype(float)
            fin = np.flatnonzero(np.isfinite(x) & (x > 0))
            if len(x) < 75 or not len(fin) or fin[0] != 0:
                continue
            v = vol.get(day)
            t = np.nan
            if v:
                vv = np.frombuffer(v, np.float32).reshape(3, 75)[2].astype(float)
                m = np.isfinite(x[:75]) & np.isfinite(vv)
                if m.sum() >= 60:
                    t = float((x[:75][m] * vv[m]).sum())
            dd.append(day); oo.append(x[0]); cc.append(x[fin[-1]]); tt.append(t)
        if len(dd) >= 200:
            data[sy] = (dd, np.array(oo), np.array(cc), np.array(tt))
    return wmom.prep(data)


@st.cache_data(ttl=3600, show_spinner=False)
def _wm_run(n, liq_top, slip, lookback, period="week"):
    import wmom
    days, syms, O, C, TV = _wm_panel()
    return wmom.report(days, syms, O, C, TV, n=n, liq_top=liq_top, slip=slip, lookback=lookback, period=period), days, len(syms)


@st.fragment
def wmom_tab():
    import wmom
    st.caption("Weekly momentum test on every F&O stock with stored history. On the last trading day of each week the stocks are ranked by their past "
               "return; the top N are bought and the bottom N shorted at the next week's first open (09:20 price) and closed at that week's last "
               "close. 'Excess' = the picks minus the average of all F&O stocks that week. The rules are fixed, nothing is fitted; the six lookbacks "
               f"are all shown so none is cherry-picked. Futures cost {wmom.COST_FUT:.0f} bp round trip per leg per week. Splits and bonuses are dropped. "
               "Research, not advice.")
    per = st.radio("Holding period", ["Weekly", "Monthly"], horizontal=True, key="wm_per",
                   help="Monthly: decide on the month's last trading day, buy the next month's first open (09:20), sell the month after's first open.")
    period = "month" if per == "Monthly" else "week"
    lbs = wmom.LOOKBACKS_M if period == "month" else wmom.LOOKBACKS
    c1, c2 = st.columns(2)
    lb = c1.selectbox("Lookback for the detail tables", list(lbs), index=4, key="wm_lb_" + period,
                      help="'Skip last' leaves out the most recent period (12-1 = classic momentum).")
    n = c2.selectbox("Stocks long / short", [5, 10, 15, 20], index=1, key="wm_n")
    c3, c4 = st.columns(2)
    liq = c3.selectbox("Stocks allowed", ["All F&O", "100 most liquid", "50 most liquid"], index=1, key="wm_liq")
    slip = c4.selectbox("Extra slippage (bp per round trip per leg)", [0, 5, 10, 15], index=2, key="wm_slip")
    liq_top = {"All F&O": 0, "100 most liquid": 100, "50 most liquid": 50}[liq]
    go = st.button("Run momentum test", key="wm_go")
    if go:
        _wm_panel.clear()
        _wm_run.clear()
    if go or st.session_state.get("wm_ran"):
        st.session_state["wm_ran"] = True
        try:
            with st.spinner("Reading the stored history and testing..."):
                r, days, ns = _wm_run(int(n), liq_top, float(slip), lb, period)
        except Exception as e:
            st.error(f"Test failed: {e}")
            return
        if "summary" not in r:
            st.info("Not enough stored history for this lookback yet.")
            return
        w = r["weeks"]
        st.caption(f"{ns} stocks, {len(days)} trading days ({days[0]} to {days[-1]}), {len(w)} {period}s tested.")
        sty = lambda d: d.style.map(_color_bp, subset=[c for c in ["avg bp/period", "excess bp/period", "net futures bp/period", "net cash bp"] if c in d.columns])
        st.markdown(f"##### {lb}: long, short and long-short")
        st.dataframe(sty(r["summary"]), hide_index=True, use_container_width=True)
        st.markdown("##### Long-short for every lookback")
        st.dataframe(sty(r["by_lookback"]), hide_index=True, use_container_width=True)
        st.markdown(f"##### {lb}: long-short by year")
        st.dataframe(sty(r["by_year"]), hide_index=True, use_container_width=True)
        ls = (w["long"] - w["short"]).set_axis(pd.to_datetime(w.week_start))
        st.line_chart((ls - 2 * (wmom.COST_FUT + float(slip))).cumsum().rename("cumulative long-short after cost (bp)"))
        st.download_button("Download weekly picks (CSV)", w.to_csv(index=False), "momentum_weeks.csv", "text/csv", key="wm_dl")
        st.caption("Look at 'net after cost, t' (about 2 or more is needed) and whether the recent years agree with the full period.")


# ======================= Pattern finder: draw a shape, find F&O stocks whose chart looks like it =======================
_PAT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pat_canvas")


@st.cache_resource
def _pat_component():
    import streamlit.components.v1 as components
    return components.declare_component("pat_canvas", path=_PAT_DIR)


@st.cache_data(ttl=3600, show_spinner=False)
def _pat_data():
    """{sym: (days, X)}: up to the last ~3 years of stored 5-min closes, X = (days, 75) float32 array."""
    cut = (datetime.now(IST).date() - timedelta(days=1100)).strftime("%Y-%m-%d")
    with LOCK:
        c = db()
        try:
            rows = c.execute("SELECT sym, day, b FROM fnod WHERE day >= ? ORDER BY sym, day", (cut,)).fetchall()
        except Exception:
            rows = []
        c.close()
    tmp = {}
    for sy, day, b in rows:
        a = np.frombuffer(b, np.float32)
        if len(a) >= 75:
            tmp.setdefault(sy, ([], []))
            tmp[sy][0].append(day)
            tmp[sy][1].append(a[:75])
    return {sy: (d, np.vstack(x)) for sy, (d, x) in tmp.items() if len(d) >= 30}


@st.fragment
def pattern_tab():
    import pattern as P
    st.caption("Draw any price shape (double top, double bottom, your own idea). The app compares it with the chart of every F&O stock "
               "and lists the ones that look most like it. Only the shape counts, not the price level or the size of the move. "
               "Research tool, not a buy or sell signal.")
    data = _pat_data()
    if not data:
        st.info("No stored 5-minute history yet. Download it first in the Settings & data tab.")
        return
    ss = st.session_state
    ss.setdefault("pat_nonce", 0)
    ss.setdefault("pat_init", [])
    names = ["(draw my own)"] + list(P.PRESETS)
    pick = st.selectbox("Start from a ready shape, or draw your own", names, key="pat_preset")
    if ss.get("pat_last") != pick:
        ss["pat_last"] = pick
        if pick in P.PRESETS:
            ss["pat_init"] = P.PRESETS[pick]
            ss["pat_nonce"] += 1
    pts = _pat_component()(init=ss["pat_init"], nonce=ss["pat_nonce"], key="pat_canvas", default=None)
    st.caption("Draw with your finger. Preset shapes can be redrawn over: Clear first. Several strokes are joined left to right.")
    c1, c2 = st.columns(2)
    tf = c1.radio("Timeframe", list(P.TF_BARS), index=1, horizontal=True, key="pat_tf")
    W = c2.slider("Pattern length (candles)", 10, 500 if tf == "1 day" else 120, 30, key="pat_W")
    mode = st.radio("Look for", ["Forming now (ends at the latest candle)", "Anywhere in the last days"], key="pat_mode")
    look = None
    if mode.startswith("Anywhere"):
        look = st.slider("Last how many days" if tf != "1 day" else "Last how many candles", 3, 120 if tf != "1 day" else 500, 20, key="pat_look")
        if tf != "1 day":
            look = look * len(P.tf_index(tf))
    with st.expander("More filters"):
        m1, m2 = st.columns(2)
        min_score = m1.slider("Minimum match", 0.50, 0.99, 0.85, 0.01, key="pat_min")
        top = m2.slider("Most stocks to show", 5, 40, 15, key="pat_top")
        stretch = st.checkbox("Allow the pattern to be a bit shorter or longer", True, key="pat_str")
        amp = st.slider("Ignore flat charts: minimum height of the pattern (%)", 0.0, 10.0, 1.0, 0.5, key="pat_amp")
    go_ = st.button("Find stocks", type="primary", key="pat_go")
    last_day = max(v[0][-1] for v in data.values())
    st.caption(f"{len(data)} F&O stocks, stored data up to {last_day}.")
    if go_:
        curve = P.resample_curve(pts, 100) if pts else None
        if curve is None:
            st.warning("Draw a shape first (or pick a ready shape).")
        else:
            with st.spinner("Comparing with every stock..."):
                rr = P.scan(data, curve, tf, W, stretch, look is None, look, min_score, amp, top)
                near = None
                if rr.empty:                                  # say how close the best stock was, so the filter can be set sensibly
                    nn = P.scan(data, curve, tf, W, stretch, look is None, look, -1.0, 0.0, 3)
                    near = ", ".join(f"{a} {b * 100:.0f}%" for a, b in zip(nn.sym, nn.score)) if len(nn) else "none (no usable price data in that range)"
                ss["pat_res"] = (rr, curve, tf, near)
    with st.expander("Track record: what happened after this pattern in the past"):
        st.caption("Finds every past match of the drawn shape in the stored history (best match per stock, no overlaps) and shows what the "
                   "price did afterwards, against the ordinary drift of the same stocks. No future data is used to find a match. "
                   "Uses the timeframe, length and filters above.")
        side = st.radio("Count a win when the price goes", ["Up (bullish pattern)", "Down (bearish pattern)"], horizontal=True, key="pat_side")
        if st.button("Show track record", key="pat_trk_go"):
            curve_t = P.resample_curve(pts, 100) if pts else None
            if curve_t is None:
                st.warning("Draw a shape first (or pick a ready shape).")
            else:
                with st.spinner("Checking every stock's history..."):
                    ss["pat_trk"] = (*P.track(data, curve_t, tf, W, stretch, min_score, amp, (5, 10, 20), side.startswith("Up")), tf, side)
        trk = ss.get("pat_trk")
        if trk:
            ev, sm_, tf_t, side_t = trk
            if ev.empty:
                st.info("No past matches at this minimum match. Lower it (for example 0.75) or draw the shape more simply.")
            else:
                st.markdown(f"**{len(ev)} past matches in {ev.sym.nunique()} stocks** ({tf_t} candles, win = price {'up' if side_t.startswith('Up') else 'down'})")
                u = "candles" if tf_t != "1 day" else "days"
                tb = pd.DataFrame({f"After": [f"{h} {u}" for h in sm_["horizon"]], "Matches": sm_["events"], "Won": txt(sm_["win"], "{:.0f}%"),
                                   "Average": txt(sm_["avg"], "{:+.2f}%"), "Median": txt(sm_["median"], "{:+.2f}%"),
                                   "Any stock, any day": txt(sm_["all_win"], "{:.0f}%") + " / " + txt(sm_["all_avg"], "{:+.2f}%"),
                                   "Edge": txt(sm_["edge"], "{:+.2f}%"), "t": txt(sm_["t"], "{:.1f}")})
                st.dataframe(tb, hide_index=True, use_container_width=True)
                st.caption("Edge = average after the pattern minus the average of any stock on any day. As a rough guide, |t| above 2 means the edge is "
                           "unlikely to be pure luck, but matches in the same weeks are not independent (the whole market moves together), "
                           "so be more careful than the number suggests. Splits and bonuses beyond 60% are ignored. Try a few different "
                           "settings and the best-looking one is probably luck.")
                st.download_button("Download every past match (CSV)", ev.to_csv(index=False), "pattern_matches.csv", "text/csv", key="pat_dl")
    res = ss.get("pat_res")
    if not res:
        return
    r, curve, tf_, near = res
    if r.empty:
        st.info("No stock matches that well. Lower the minimum match, or draw the shape more simply."
                + (f" Closest right now: {near}." if near else ""))
        return
    sm = sectors_cached()
    m = P.TF_BARS[tf_]

    def lab(d, b):
        return d[5:] if tf_ == "1 day" else f"{d[5:]} {P.bar_time(b)}"
    show = pd.DataFrame({"Stock": r.sym, "Match": (r.score * 100).round(0).astype(int).astype(str) + "%", "Sector": r.sym.map(sm).fillna(""),
                         "From": [lab(d, b) for d, b in zip(r.d0, r.b0)], "To": [lab(d, b) for d, b in zip(r.d1, r.b1)],
                         "Candles": r.W, "Change": txt(r.move, "{:+.1f}%")})
    st.markdown(f"**{len(r)} stocks look like your pattern** ({tf_} candles; From and To are candle closes)")
    st.dataframe(show, hide_index=True, use_container_width=True)
    sym = st.selectbox("Candle chart", list(r.sym), key="pat_sym")
    row = r[r.sym == sym].iloc[0]
    days, X = data[sym]
    v, dn, bn = P.to_tf(X, tf_)
    win = v[int(row.s): int(row.e) + 1]
    z = P.znorm(win)
    zc = P.znorm(P.resample_curve_arr(curve, len(win)))
    st.line_chart(pd.DataFrame({"Your drawing": zc, sym: z}), height=200)
    st.caption("Both lines are rescaled to the same height, so you can see how close the shapes are.")
    try:
        ids = ids_cached()
        d0 = datetime.strptime(row.d0, "%Y-%m-%d").date() - timedelta(days=30 if tf_ == "1 day" else 3)
        raw = range_5m(ids[sym], d0.strftime("%Y-%m-%d"), row.d1)
        if raw.empty:
            raise ValueError("no candles returned")
        tfv = "D" if tf_ == "1 day" else m * 5

        def key_of(d, b):
            return bar_key(datetime.strptime(d, "%Y-%m-%d") + timedelta(hours=9, minutes=15 + 5 * int(b)), tfv)
        out = resample(raw, tfv)
        marks = [{"key": key_of(row.d0, row.b0), "p": float(v[int(row.s)]), "text": "start", "shape": "triangle-up"},
                 {"key": key_of(row.d1, row.b1), "p": float(v[int(row.e)]), "text": "end", "shape": "square"}]
        show_candles(out, marks)
    except Exception as e:
        st.caption(f"Live candles not available ({str(e)[:100]}). Showing stored closes.")
        pad = max(0, int(row.s) - 20)
        st.line_chart(pd.Series(v[pad: int(row.e) + 1], name=sym), height=260)



with tab1:
    intraday_tab()
with tab2:
    swing_tab()
with tab4:
    momentum_tab()
with tab5:
    btst_tab()
with tab6:
    wmom_tab()
with tab7:
    pattern_tab()
with tab3:
    settings_tab()

# === END OF app.py (if you do not see this line at the bottom, the paste was cut off) ===
