"""Batch of 16 Dec 2026: strategies published in Technical Analysis of Stocks & Commodities (TASC,
2024-2026; rules from the Traders' Tips implementations), Quantpedia's 2022-2026 Bitcoin articles and
two crypto papers. Only sources that state entry and exit rules are included, with their published
defaults. Long only: a short signal means exit to cash.
Every signal and crypto weight function is causal: a row only uses candles up to and including its own."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from ..data import TF
from ..generic import signal, weights
from ..lib import crossed_above, crossed_below, highest, macd, merge_informative, rsi, sma
from ..strategies import UsEtfBot
from .crypto_ft import _out

PI, R2 = math.pi, 1.414                     # Ehlers writes sqrt(2) as 1.414


# ============================================================================== Ehlers' filters
def _coef(period: float) -> tuple[float, float]:
    """(c2, c3) of Ehlers' two-pole filters for a critical period."""
    a1 = math.exp(-R2 * PI / period)
    return 2 * a1 * math.cos(R2 * PI / period), -a1 * a1


def _iir(b, period: float, x: pd.Series, seed_input: bool) -> pd.Series:
    """y = b0 x + b1 x[1] + b2 x[2] + c2 y[1] + c3 y[2]; the first 4 bars are the input (or 0)."""
    c2, c3 = _coef(period)
    v = x.to_numpy(float)
    if len(v) <= 4:
        return pd.Series(v if seed_input else 0.0, index=x.index)
    y = np.empty(len(v))
    y[:4] = v[:4] if seed_input else 0.0
    drive = b[0] * v[4:] + b[1] * v[3:-1] + b[2] * v[2:-2]
    y[4:], _ = lfilter([1.0], [1.0, -c2, -c3], drive, zi=[c2 * y[3] + c3 * y[2], c3 * y[3]])
    return pd.Series(y, index=x.index)


def highpass(x: pd.Series, period: float) -> pd.Series:
    c2, c3 = _coef(period)
    c1 = (1 + c2 - c3) / 4
    return _iir((c1, -2 * c1, c1), period, x, False)


def supersmoother(x: pd.Series, period: float) -> pd.Series:
    c2, c3 = _coef(period)
    c1 = 1 - c2 - c3
    return _iir((c1 / 2, c1 / 2, 0.0), period, x, True)


def ultimate_smoother(x: pd.Series, period: float) -> pd.Series:
    c2, c3 = _coef(period)
    c1 = (1 + c2 - c3) / 4
    return _iir((1 - c1, 2 * c1 - c2, -(c1 + c3)), period, x, True)


def hann(x: pd.Series, n: int) -> pd.Series:
    """Hann-windowed moving average of the last n values."""
    w = 1 - np.cos(2 * PI * np.arange(1, n + 1) / (n + 1))
    v = x.to_numpy(float)
    out = np.full(len(v), np.nan)
    if len(v) >= n:
        out[n - 1:] = np.convolve(v, w / w.sum(), mode="valid")
    return pd.Series(out, index=x.index)


def _rms(x: pd.Series, n: int) -> pd.Series:
    return np.sqrt((x ** 2).rolling(n).mean())


def _prev(s: pd.Series) -> pd.Series:
    return s.shift(1)


def _cross0(x: pd.Series, df) -> pd.DataFrame:
    """Buy when x crosses above zero, sell when it crosses below."""
    return _out(df, (x > 0) & (_prev(x) <= 0), (x < 0) & (_prev(x) >= 0))


# ============================================================================== TASC, single market
def _smoother_trail(df, center, half):
    """Long while the smoother rises; out when the close leaves the channel on the downside."""
    lower = center - half
    below = df["close"] < lower
    return _out(df, (center > _prev(center)) & ~below & half.notna(), below)


@signal("tasc_ultimate_channel")
def ultimate_channel(df, p, info):
    """Ehlers (TASC 5/2024) Ultimate Channel(20, 20, 1): UltimateSmoother +- the smoothed true range."""
    c, pc = df["close"], df["close"].shift(1)
    tr = np.maximum(df["high"], pc.fillna(df["high"])) - np.minimum(df["low"], pc.fillna(df["low"]))
    return _smoother_trail(df, ultimate_smoother(c, float(p.get("length", 20))),
                           float(p.get("mult", 1)) * ultimate_smoother(tr, float(p.get("str_length", 20))))


@signal("tasc_ultimate_bands")
def ultimate_bands(df, p, info):
    """Ehlers (TASC 5/2024) Ultimate Bands(20, 1): UltimateSmoother +- the RMS distance of the close."""
    n, c = int(p.get("length", 20)), df["close"]
    us = ultimate_smoother(c, n)
    return _smoother_trail(df, us, float(p.get("mult", 1)) * _rms(c - us, n))


@signal("tasc_precision_trend")
def precision_trend(df, p, info):
    """Ehlers (TASC 9/2024): trend = highpass(250) - highpass(40); trade its rate of change's zero cross."""
    c = df["close"]
    t = highpass(c, float(p.get("long", 250))) - highpass(c, float(p.get("short", 40)))
    return _cross0(t.diff(), df)


@signal("tasc_ultimate_oscillator")
def ultimate_oscillator(df, p, info):
    """Ehlers (TASC 4/2025): highpass(2 x 20) - highpass(20) over its 100-bar RMS; long above zero."""
    c, e = df["close"], float(p.get("band_edge", 20))
    s = highpass(c, e * float(p.get("bandwidth", 2))) - highpass(c, e)
    u = s / _rms(s, 100)
    return _out(df, u > 0, (u < 0) & (_prev(u) >= 0))


def _linreg(y: pd.Series, n: int) -> tuple[pd.Series, pd.Series]:
    """(slope, value at the current bar) of the least-squares line over the last n bars."""
    v = y.to_numpy(float)
    x = np.arange(n) - (n - 1) / 2
    sl = np.full(len(v), np.nan)
    if len(v) >= n:
        sl[n - 1:] = np.convolve(v, x[::-1] / (x @ x), mode="valid")
    slope = pd.Series(sl, index=y.index)
    return slope, sma(y, n) + slope * (n - 1) / 2


@signal("tasc_projected_ma")
def projected_ma(df, p, info):
    """Ehlers (TASC 3/2025) Projected Moving Average(30) = SMA + slope x length / 2; buy its upturn."""
    n, c = int(p.get("length", 30)), df["close"]
    d = (sma(c, n) + _linreg(c, n)[0] * n / 2).diff()
    return _out(df, (d > 0) & (_prev(d) <= 0), (d < 0) & (_prev(d) >= 0))


def _channel(df, n):
    """Kaufman's regression channel: the line plus/minus the furthest high/low of the window from it,
    projected one bar forward. Returned for the bar it applies to (bands known one bar earlier)."""
    slope, end = _linreg(df["close"], n)
    up = pd.concat([df["high"].shift(i) - (end - i * slope) for i in range(n + 1)], axis=1).max(axis=1, skipna=False)
    dn = pd.concat([(end - i * slope) - df["low"].shift(i) for i in range(n + 1)], axis=1).max(axis=1, skipna=False)
    return slope, (end + up + slope).shift(1), (end - dn + slope).shift(1)


@signal("tasc_channel_slope")
def channel_slope(df, p, info):
    """Kaufman (TASC 5/2025) rule 1: follow the sign of the 40-bar regression slope."""
    return _cross0(_linreg(df["close"], int(p.get("period", 40)))[0], df)


@signal("tasc_channel_breakout")
def channel_breakout(df, p, info):
    """Kaufman (TASC 5/2025) rule 2: buy a close above the projected upper band, sell below the lower."""
    _, up, lo = _channel(df, int(p.get("period", 40)))
    return _out(df, df["close"] > up, df["close"] < lo)


@signal("tasc_channel_inside")
def channel_inside(df, p, info):
    """Kaufman (TASC 5/2025) rule 3: in a rising channel buy the lowest 20% of it, sell the top 20%."""
    slope, up, lo = _channel(df, int(p.get("period", 40)))
    z = float(p.get("zone", 0.2)) * (up - lo)
    c = df["close"]
    ex = (c >= up - z) | (slope < 0)
    return _out(df, (slope > 0) & (c <= lo + z) & ~ex, ex)


@signal("tasc_cybernetic_dual_roc")
def cybernetic_dual_roc(df, p, info):
    """Ehlers (TASC 6/2025): SuperSmoother(20), highpass 55 and 156; long while both 2-bar ROCs > 0."""
    s = supersmoother(df["close"], float(p.get("lp", 20)))
    r1, r2 = (highpass(s, float(p.get(k, d))).diff(2) for k, d in (("fast", 55), ("slow", 156)))
    return _out(df, (r1 > 0) & (r2 > 0), (r1 < 0) | (r2 < 0))


@signal("tasc_reversion_index")
def reversion_index(df, p, info):
    """Ehlers (TASC 1/2026): net / absolute 20-bar price change; SuperSmoother(4) crosses SuperSmoother(8)."""
    n = int(p.get("length", 20))
    d = df["close"].diff().fillna(0.0)
    ri = (d.rolling(n, min_periods=1).sum() / d.abs().rolling(n, min_periods=1).sum().replace(0, np.nan)).fillna(0.0)
    trig, smooth = supersmoother(ri, 4), supersmoother(ri, 8)
    return _out(df, crossed_above(trig, smooth), crossed_below(trig, smooth))


@signal("tasc_synthetic_osc")
def synthetic_osc(df, p, info):
    """Ehlers (TASC 4/2026) Synthetic Oscillator(12, 25): a sine wave driven by the measured dominant
    cycle, phase reset at the bandpass zero crosses; Hann(12)-smoothed, trade its turns."""
    lo, up, c = float(p.get("lower", 12)), float(p.get("upper", 25)), df["close"]
    lp = supersmoother(highpass(hann(c, 12).fillna(c), up), lo)
    re = (lp / _rms(lp, 100)).fillna(0.0)
    q = re.diff().fillna(0.0)
    im = (q / _rms(q, 100)).fillna(0.0)
    den = (re.diff() * im - im.diff() * re).to_numpy()
    num = (6.28 * (re ** 2 + im ** 2)).to_numpy()
    mid = math.sqrt(lo * up)
    bp = ultimate_smoother(highpass(c, mid), mid).to_numpy()
    n = len(c)
    out = np.zeros(n)
    dc, phase = lo, 0.0
    for i in range(1, n):
        if np.isfinite(den[i]) and den[i] != 0:
            dc = num[i] / den[i]
        dc = min(max(dc, lo), up)
        phase += 360.0 / dc
        if bp[i] > 0 >= bp[i - 1]:
            phase = 180.0 / dc
        elif bp[i] < 0 <= bp[i - 1]:
            phase = 180.0 + 180.0 / dc
        s = math.sin(math.radians(phase))
        if 0 < phase < 90 and s < out[i - 1] or 180 < phase < 270 and s > out[i - 1]:
            s = out[i - 1]
        out[i] = s
    osc = hann(pd.Series(out, index=df.index), int(p.get("smooth", 12)))
    return _cross0(osc.diff(), df)


@signal("tasc_autotune")
def autotune(df, p, info):
    """Ehlers (TASC 5/2026) AutoTune filter, TradeStation strategy inputs (26, 0.22, -0.22): a bandpass
    tuned to twice the lag of the lowest autocorrelation; trade its 2-bar change's zero cross."""
    n, bw, th = int(p.get("window", 26)), float(p.get("bandwidth", 0.22)), float(p.get("threshold", -0.22))
    c = df["close"]
    flt = highpass(c, n)
    ac = np.column_stack([flt.rolling(n).corr(flt.shift(k)).to_numpy() for k in range(1, n + 1)])
    ac = np.where(np.isfinite(ac), ac, 1.0)
    mc, lag = ac.min(axis=1), ac.argmin(axis=1) + 1
    v = c.to_numpy(float)
    bp = np.zeros(len(v))
    dc = float(n)
    for i in range(2, len(v)):
        dc = min(max(2.0 * lag[i], dc - 2), dc + 2) if mc[i] < 1 else dc
        dc = max(dc, 2.0)
        l1, g1 = math.cos(2 * PI / dc), math.cos(bw * 2 * PI / dc)
        s1 = 1 / g1 - math.sqrt(max(1 / g1 ** 2 - 1, 0.0))
        bp[i] = 0.5 * (1 - s1) * (v[i] - v[i - 2]) + l1 * (1 + s1) * bp[i - 1] - s1 * bp[i - 2]
    roc = pd.Series(bp, index=df.index).diff(2)
    ok = pd.Series(mc < th, index=df.index)
    return _out(df, (roc > 0) & (_prev(roc) <= 0) & ok, (roc < 0) & (_prev(roc) >= 0) & ok & (flt > 0))


@signal("tasc_adaptive_supersmoother")
def adaptive_supersmoother(df, p, info):
    """Ehlers (TASC 9/2026): a SuperSmoother whose period shrinks with the normalised speed of a fixed
    SuperSmoother(20); long while the adaptive one is above the fixed one."""
    n, c = float(p.get("period", 20)), df["close"]
    ss = supersmoother(c, n)
    d = ss.diff()
    roc = (d / _rms(d, int(p.get("rms", 81)))).abs().clip(upper=2).fillna(0.0)
    per = (n * (1 - 0.5 * roc) ** 2).clip(lower=2).to_numpy()
    v = c.to_numpy(float)
    y = v.copy()
    for i in range(4, len(v)):
        c2, c3 = _coef(per[i])
        y[i] = (1 - c2 - c3) / 2 * (v[i] + v[i - 1]) + c2 * y[i - 1] + c3 * y[i - 2]
    osc = pd.Series(y, index=df.index) - ss
    return _out(df, osc > 0, osc < 0)


@signal("tasc_adaptive_threshold")
def adaptive_threshold(df, p, info):
    """Bufi (TASC 10/2024): buy RSI(2) < 14 x 6 x BAT, BAT = 8-bar regression slope / standard deviation,
    clamped to +-0.5; the exit is a 29-bar time stop (in the family's risk rules)."""
    c, n = df["close"], int(p.get("adapt_len", 8))
    bat = (_linreg(c, n)[0] / c.rolling(n).std(ddof=0)).clip(-0.5, 0.5)
    lim = float(p.get("level", 14)) * float(p.get("k", 6)) * bat
    return _out(df, rsi(c, 2) < lim, pd.Series(False, index=df.index))


# ============================================================================== Bitcoin articles and papers
@signal("qp_crypto_evening")
def crypto_evening(df, p, info):
    """Vojtko & Padysak (Quantpedia 2022): own Bitcoin from 21:00 to 23:00 UTC only (1-hour candles)."""
    end = (df.index + TF["1h"]).hour
    return _out(df, pd.Series(end == int(p.get("buy_hour", 21)), index=df.index),
                pd.Series(end == int(p.get("sell_hour", 23)), index=df.index))


@signal("qp_mtf_macd")
def mtf_macd(df, p, info):
    """Quantpedia (Nov 2025) 'D1H1 STOP': hourly MACD cross up while the last closed daily candle's MACD
    is above its signal; out at the first hourly candle that closes below its open."""
    d = info["1d"]
    m, s, _ = macd(d["close"])
    up = merge_informative(df, pd.DataFrame({"up": (m > s).astype(float)}, index=d.index), TF["1h"], TF["1d"])["up_inf"]
    hm, hs, _ = macd(df["close"])
    return _out(df, crossed_above(hm, hs) & (up > 0), df["close"] < df["open"])


@lru_cache(maxsize=4)
def _holiday_window(first: str, last: str) -> tuple:
    """(NYSE sessions, the sessions from one before to one after each US federal holiday)."""
    import exchange_calendars as xcals
    from pandas.tseries.holiday import USFederalHolidayCalendar
    ses = xcals.get_calendar("XNYS").sessions
    ses = ses[(ses >= pd.Timestamp(first)) & (ses <= pd.Timestamp(last) + pd.Timedelta(days=15))]
    win = set()
    for h in USFederalHolidayCalendar().holidays(first, pd.Timestamp(last) + pd.Timedelta(days=12)):
        before, after = ses[ses < h], ses[ses > h]
        if len(before) and len(after):
            win |= {before[-1], after[0]} | ({h} if h in ses else set())
    return ses, frozenset(win)


@signal("qp_preholiday")
def preholiday(df, p, info):
    """Quantpedia (Sep 2025): on the sessions D-1 to D+1 around a US holiday, buy a close above the
    previous 5 sessions' closes and sell at the next session's close."""
    day = df.index.tz_localize(None).normalize()
    ses, win = _holiday_window(f"{day[0]:%Y-%m-%d}", f"{day[-1]:%Y-%m-%d}")
    is_ses = day.isin(ses)
    c = df["close"][is_ses]
    high = (c > highest(c, int(p.get("n", 5))).shift(1)).reindex(df.index, fill_value=False)
    buy = high & pd.Series(day.isin(list(win)), index=df.index)
    return _out(df, buy, pd.Series(is_ses, index=df.index) & ~buy)


@signal("btc_intraday_tsmom")
def btc_intraday_tsmom(df, p, info):
    """Shen, Urquhart & Wang (2022): own 16:30-17:00 New York time when the return from the previous
    17:00 to 9:30 is positive and that of 16:00-16:30 is negative (15-minute candles)."""
    end = (df.index + TF["15m"]).tz_convert("America/New_York")
    hm = pd.Series(end.hour * 100 + end.minute, index=df.index)
    c = df["close"]
    prev_close = c.where(hm == 1700).ffill()
    overnight = (c / prev_close - 1).where(hm == 930).ffill(limit=40)
    late = c / c.shift(2) - 1
    return _out(df, (hm == 1630) & (overnight > 0) & (late < 0), hm == 1700)


@weights("crypto_prospect_theory")
def crypto_prospect_theory(panel, p, extra):
    """Prospect theory value (Tversky-Kahneman 1992 parameters) of each coin's last 52 weekly log returns
    in excess of the equal-weighted market; hold the lowest decile (2 of 18 coins)."""
    n, k = int(p.get("weeks", 52)), int(p.get("k", 2))
    a, lam, g, d = 0.88, 2.25, 0.61, 0.69
    r = np.log(panel.close / panel.close.shift(7))
    r = r.sub(r.mean(axis=1), axis=0)
    cube = np.sort(np.stack([r.shift(7 * i).to_numpy() for i in range(n)]), axis=0)      # NaN sorts last
    i = np.arange(1, n + 1)

    def w(q, e):
        return q ** e / (q ** e + (1 - q) ** e) ** (1 / e)
    neg = (w(i / n, d) - w((i - 1) / n, d))[:, None, None]
    pos = (w((n - i + 1) / n, g) - w((n - i) / n, g))[:, None, None]
    val = np.where(cube < 0, -lam * np.abs(cube) ** a * neg, np.abs(cube) ** a * pos).sum(axis=0)
    tk = pd.DataFrame(val, index=panel.index, columns=panel.names)
    return ((tk.rank(axis=1, method="first") <= k) & tk.notna()).astype(float) / k


# ============================================================================== US ETF allocation
def _row(panel, w: dict) -> pd.DataFrame:
    return pd.DataFrame([w], index=panel.index[-1:]).reindex(columns=panel.names).fillna(0.0)


@weights("qp_qqq_btc_rotation")
def qqq_btc_rotation(panel, p, extra):
    """Quantpedia (Jul 2026): per lookback (10, 20, 30 sessions) hold the first asset of `order` whose
    close is above its previous highest close, else cash; the three signals are averaged."""
    c, out = panel.close.ffill(), {}
    lbs = p.get("lookbacks", [10, 20, 30])
    if len(c) <= max(lbs):
        return None
    for n in lbs:
        for a in p["order"]:
            if c[a].iloc[-1] > c[a].iloc[-n - 1:-1].max():
                out[a] = out.get(a, 0.0) + 1 / len(lbs)
                break
    return _row(panel, out)


@weights("qp_gold_btc_momentum")
def gold_btc_momentum(panel, p, extra):
    """Quantpedia (May 2026): at Wednesday's close hold the better of IBIT and GLD by X-week return if
    positive, else cash; averaged over the lookbacks; optionally scaled to at most 20% volatility."""
    if pd.Timestamp(extra["day"]).dayofweek != 2:
        return None
    c = panel.close[["IBIT", "GLD"]].ffill().resample("W-WED").last()
    lbs, cap, out = p.get("weeks", [4, 8, 12]), p.get("vol_cap"), {}
    if len(c) <= max(lbs) + 1 or c.iloc[-max(lbs) - 1:].isna().any().any():
        return None
    vol = c.pct_change().iloc[-12:].std() * math.sqrt(52)
    for n in lbs:
        r = c.iloc[-1] / c.iloc[-n - 1] - 1
        b = r.idxmax()
        if r[b] > 0:
            out[b] = out.get(b, 0.0) + (min(1.0, float(cap) / vol[b]) if cap else 1.0) / len(lbs)
    return _row(panel, out)


@weights("tasc_risk_on_off")
def risk_on_off(panel, p, extra):
    """Di Prima & Baruffa (TASC 7/2026): SPY above its 200-day average, VIX below VIX3M, 100-day z-score
    of HYG/IEF above -2: all three 100% SPY, two 50%, fewer 0%."""
    c = panel.close.ffill()
    ratio = c["HYG"] / c["IEF"]
    z = (ratio.iloc[-1] - ratio.iloc[-100:].mean()) / ratio.iloc[-100:].std(ddof=0)
    need = [c["SPY"].iloc[-200:].mean(), c["^VIX"].iloc[-1], c["^VIX3M"].iloc[-1], z]
    if len(c) < 200 or not np.isfinite(need).all():
        return None
    n = int(c["SPY"].iloc[-1] > need[0]) + int(need[1] < need[2]) + int(z > -2)
    return _row(panel, {"SPY": {3: 1.0, 2: 0.5}.get(n, 0.0)})


# ============================================================================== One Percent A Week
class OnePercentWeekBot(UsEtfBot):
    """Dion Kurczek's 'One Percent A Week' (TASC 3/2026) and its adaptive version (TASC 6/2026).
    mode dip: limit buy 1% under the week's first open, good for the week, one trade a week; from the
      next session a limit sell 1% above the entry; once the price has been 0.5% under the entry, a
      limit sell at the entry instead; otherwise out at the week's last close.
    mode adaptive: buy the week's first open; stop -1.5%, target +7%; at the first close the target is
      raised to 1.07 x 1.011 if the gain is above 0.3%, or cut to +2.5% if there is no gain; out at
      the second close if the first day made over 2% and the trade is now under 3%; otherwise out at
      the week's last close."""

    def _week(self, day):
        d = pd.Timestamp(day)
        idx = self.sessions.index
        mon = d - pd.Timedelta(days=d.dayofweek)
        days = idx[(idx >= mon) & (idx < mon + pd.Timedelta(days=7))]
        return f"{mon:%Y-%m-%d}", list(days).index(d), len(days)

    def _exits(self, ctx, iid, stop, tp, same_bar=False):
        ctx.cancel("opw:exit", iid)
        if stop:
            ctx.place(iid, "sell", "stop", qty=ctx.qty(iid), price=stop, tag="opw:exit stop", same_bar=same_bar)
        if tp:
            ctx.place(iid, "sell", "limit", qty=ctx.qty(iid), price=tp, tag="opw:exit target", same_bar=same_bar)

    def on_bar(self, ctx, bars: dict) -> None:
        sess = self._session(ctx.ts)
        iid = self.instruments()[0]
        if sess is None or iid not in bars:
            return
        day = f"{sess['open'].tz_convert('America/New_York'):%Y-%m-%d}"
        week, k, _ = self._week(day)
        st, adaptive = ctx.state, self.p.get("mode") == "adaptive"
        left = sess["close"] - ctx.ts
        if k == 0 and st.get("week") != week and left > pd.Timedelta(minutes=10):
            st["week"] = week
            if ctx.qty(iid) <= 0:
                ctx.cancel("opw:buy", iid)
                eur = min(ctx.equity(), ctx.cash_eur()) * 0.99
                if adaptive:                             # first week only: no earlier candle to order on
                    ctx.place(iid, "buy", "market", eur=eur, tag="opw:buy the week's open")
                else:
                    ctx.place(iid, "buy", "limit", eur=eur, price=float(bars[iid]["open"]) * 0.99,
                              tag="opw:buy 1% under the week's open")
        pos = st.get("pos")
        if pos and not adaptive and ctx.qty(iid) > 0:
            if not pos.get("be") and float(bars[iid]["low"]) <= pos["px"] * 0.995:
                pos["be"] = True
                self._exits(ctx, iid, None, pos["px"])
            elif not pos.get("be") and day > pos["day"] and not ctx.orders("opw:exit", iid):
                self._exits(ctx, iid, None, pos["px"] * 1.01)
        super().on_bar(ctx, bars)

    def on_close(self, ctx, bars: dict, sess, day: str) -> None:
        iid = self.instruments()[0]
        if iid not in bars:
            return
        _, k, n = self._week(day)
        pos = ctx.state.get("pos")
        if k == n - 1:
            ctx.cancel("opw:", iid)
            if ctx.qty(iid) > 0:
                ctx.place(iid, "sell", "market", qty=ctx.qty(iid), tag="opw:sell at the week's close")
            return
        if self.p.get("mode") != "adaptive" or not pos or ctx.qty(iid) <= 0:
            return
        e, gain = pos["px"], float(bars[iid]["close"]) / pos["px"] - 1
        if k == 0:
            pos["day1"] = gain
            if gain > 0.003:
                self._exits(ctx, iid, e * 0.985, e * 1.07 * 1.011)
            elif gain <= 0:
                self._exits(ctx, iid, e * 0.985, e * 1.025)
        elif k == 1 and pos.get("day1", 0.0) > 0.02 and gain < 0.03:
            ctx.cancel("opw:exit", iid)
            ctx.place(iid, "sell", "market", qty=ctx.qty(iid), tag="opw:sell, momentum failure")

    def on_last_candle(self, ctx, bars: dict, sess, day: str) -> None:
        iid = self.instruments()[0]
        _, k, n = self._week(day)
        if self.p.get("mode") == "adaptive" and k == n - 1 and ctx.qty(iid) <= 0 and not ctx.orders("opw:buy", iid):
            nxt = self.sessions.index[self.sessions.index > pd.Timestamp(day)]
            if len(nxt):
                ctx.state["week"] = self._week(nxt[0])[0]
                ctx.place(iid, "buy", "market", eur=ctx.equity() * 0.99, tag="opw:buy the week's open")

    def on_fill(self, ctx, order, fill) -> None:
        iid = order["inst"]
        if order["side"] == "buy":
            day = f"{ctx.ts.tz_convert('America/New_York'):%Y-%m-%d}"
            ctx.state["pos"] = {"px": fill.price, "day": day}
            if self.p.get("mode") == "adaptive":
                self._exits(ctx, iid, fill.price * 0.985, fill.price * 1.07, same_bar=True)
        elif ctx.qty(iid) <= 1e-12:
            ctx.cancel("opw:exit", iid)
            ctx.state.pop("pos", None)
