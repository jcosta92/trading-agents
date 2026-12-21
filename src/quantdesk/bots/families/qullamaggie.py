"""Kristjan Kullamägi ("Qullamaggie") breakout setup, from his own description:
https://qullamaggie.com/my-3-timeless-setups-that-have-made-me-tens-of-millions/

His rules (quoted) and how they are turned into code:
  * "Scan for the 1 or 2% of stocks that are up the most" over 1, 3 and 6 months -> each evening,
    the top 2% of the universe by 21-, 63- or 126-day return (any of the three).
  * A prior move of "30-100%+" within the last 1-3 months -> the consolidation's high is at least 30%
    above the lowest low of the 63 trading days before it.
  * An "orderly pullback and consolidation with higher lows and tightening range", "2 weeks to 2
    months", the stock "surfing" the rising 10- and 20-day moving averages -> the high was set 10 to 42
    trading days ago; the pullback from it is at most 25%; the last 5 days' lows are above the lows
    earlier in the consolidation; the last 5 days' average range is below the consolidation's; close
    above the 20-day average, 10-day above 20-day, 20-day rising.
  * "Enter on the opening range highs" (the first 1-, 5- or 60-minute candle) as it breaks out ->
    next day, a buy stop at the higher of the 60-minute opening range high and the top of the last two
    weeks' range (the consolidation's recent range), live for that day only. 60-minute candles are
    used because Yahoo keeps 5-minute data for only 60 days and the test replays from 12 Oct.
  * "Stop is always lows of the day and stop should not be wider than the ATR or ADR" -> stop at the
    day's low so far when the order fills, never more than one ADR (20-day average daily range) below
    the entry; no entry while the day's low is already more than an ADR below the trigger.
  * "My risk on most trades is usually 0.25-1%", "positions are 10-20% of account size" -> 0.5% of
    equity at risk per trade, at most 20% of equity in one stock.
  * "Sell 1/3 to 1/2 of the position after 3-5 days, and then move the stop to break even" -> a third
    sold after the third close, stop to the entry price.
  * Trail the rest with the 10- or 20-day average: "wait for the first CLOSE below" -> sold at the next
    open after the first close below the 10-day (variant ma10) or 20-day (variant ma20) average.
No market filter: the article gives none for this setup.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..strategies import Bot

DAY = pd.Timedelta(days=1)


def scan(daily: dict[str, pd.DataFrame], p: dict) -> dict[pd.Timestamp, list[dict]]:
    """Setups found on each evening's daily data, keyed by the evening's date: the stocks to watch on
    the next session, with the breakout level (pivot) and ADR. Uses only data up to that evening."""
    if not daily:
        return {}
    close = pd.DataFrame({t: d["close"] for t, d in daily.items()}).sort_index()
    high = pd.DataFrame({t: d["high"] for t, d in daily.items()}).reindex(close.index)
    low = pd.DataFrame({t: d["low"] for t, d in daily.items()}).reindex(close.index)
    vol = pd.DataFrame({t: d["volume"] for t, d in daily.items()}).reindex(close.index)
    top = float(p.get("top_pct", 0.02))
    leader = None
    for n in (21, 63, 126):                  # 1, 3 and 6 months
        r = close / close.shift(n) - 1
        rk = r.rank(axis=1, pct=True)
        hit = rk >= 1 - top
        leader = hit if leader is None else (leader | hit)
    rng = high / low - 1
    adr = rng.rolling(20).mean()
    dvol = (close * vol).rolling(20).mean()
    sma10, sma20 = close.rolling(10).mean(), close.rolling(20).mean()
    lo_min, hi_max = int(p.get("min_base_days", 10)), int(p.get("max_base_days", 42))
    win = hi_max + 1
    H, L, C = high.to_numpy(), low.to_numpy(), close.to_numpy()
    RNG = rng.to_numpy()
    low63 = low.rolling(63, min_periods=40).min().to_numpy()
    T, N = H.shape
    out: dict[pd.Timestamp, list[dict]] = {}
    min_move, max_pull = float(p.get("min_move", 0.30)), float(p.get("max_pullback", 0.25))
    pivot_days = int(p.get("pivot_days", 10))
    for t in range(max(win, 130), T):
        ok = leader.iloc[t].to_numpy() & (dvol.iloc[t].to_numpy() >= float(p.get("min_dollar_volume", 20e6))) \
            & (C[t] >= float(p.get("min_price", 5.0))) & (adr.iloc[t].to_numpy() > 0)
        ok &= (C[t] > sma20.iloc[t].to_numpy()) & (sma10.iloc[t].to_numpy() > sma20.iloc[t].to_numpy()) \
            & (sma20.iloc[t].to_numpy() > sma20.iloc[t - 5].to_numpy())
        cols = np.flatnonzero(np.nan_to_num(ok, nan=0).astype(bool))
        if not len(cols):
            continue
        day = close.index[t]
        found = []
        for j in cols:
            h = H[t - hi_max:t + 1, j]
            if np.isnan(h).any():
                continue
            k = int(np.argmax(h))                       # the consolidation's high
            age = hi_max - k                            # trading days since it
            if not lo_min <= age <= hi_max:
                continue
            pk = t - age
            peak = H[pk, j]
            base_low = L[pk + 1:t + 1, j]
            if not np.isfinite(low63[pk - 1, j]) or peak / low63[pk - 1, j] - 1 < min_move:
                continue                                # no 30%+ move into the high
            if (peak - np.nanmin(base_low)) / peak > max_pull:
                continue                                # not an orderly pullback
            early, late = base_low[:-5], base_low[-5:]
            if not len(early) or np.nanmin(late) <= np.nanmin(early):
                continue                                # no higher lows
            if np.nanmean(RNG[t - 4:t + 1, j]) >= np.nanmean(RNG[pk + 1:t + 1, j]):
                continue                                # range not tightening
            pivot = float(np.nanmax(H[t - pivot_days + 1:t + 1, j]))
            if C[t, j] >= pivot:
                continue
            found.append({"ticker": close.columns[j], "pivot": round(pivot, 4), "adr": round(float(adr.iat[t, j]), 5),
                          "peak": round(float(peak), 4), "base_days": int(age)})
        if found:
            out[day] = found
    return out


class QullamaggieBreakoutBot(Bot):
    """Long-only breakouts of momentum leaders' consolidations (see the module docstring). 60-minute US
    candles; decisions on each candle's close, orders filled from the next candle."""
    timeframe = "1h"

    def __init__(self, bot_id, spec):
        super().__init__(bot_id, spec)
        self.sessions = None
        self.setups: dict[pd.Timestamp, list[dict]] = {}
        self.daily: dict[str, pd.DataFrame] = {}
        self.universe: list[str] = []

    def instruments(self) -> list[str]:
        return list(self.universe)

    def warmup(self) -> int:
        return 0

    def prepare(self, daily: dict[str, pd.DataFrame]) -> None:
        self.daily = daily
        self.setups = scan(daily, self.p)

    def watch_for(self, session_day: pd.Timestamp) -> list[dict]:
        """Setups found on the evening before `session_day` (the previous trading day)."""
        prev = self.sessions.index[self.sessions.index < session_day]
        return self.setups.get(prev[-1], []) if len(prev) else []

    def _session(self, ts):
        day = ts.tz_convert("America/New_York").normalize().tz_localize(None)
        if self.sessions is None or day not in self.sessions.index:
            return None, day
        return self.sessions.loc[day], day

    def on_bar(self, ctx, bars: dict) -> None:
        sess, day = self._session(ctx.ts)
        if sess is None:
            return
        st = ctx.state
        end = ctx.ts + pd.Timedelta(hours=1)
        today = str(day.date())
        if st.get("day") != today:                        # first candle of a new session
            prev = st.get("day")
            if prev and st.get("eod") != prev:            # that day's last candle never came (data gap)
                st["eod"] = prev
                self._after_close(ctx, bars, pd.Timestamp(prev))
            ctx.cancel("qm:entry")                        # entry orders live for their day only
            st["day"] = today
        if ctx.ts == sess["open"]:
            self._entries(ctx, bars, day)
        elif ctx.ts < sess["close"]:
            self._check_entries(ctx, bars, day)
        if end >= sess["close"] and st.get("eod") != today:
            st["eod"] = today
            ctx.cancel("qm:entry")
            self._after_close(ctx, bars, day)

    # entries ----------------------------------------------------------------------------------
    def _today_low(self, ctx, iid, day, before=None) -> float | None:
        """Low of the day from the candles that closed (those before `before`, if given)."""
        h = ctx.hist(iid)
        if h is None or not len(h):
            return None
        if before is not None:
            h = h[h.index < before]
        ny = h.index.tz_convert("America/New_York").tz_localize(None).normalize()
        d = h[ny == day]
        return float(d["low"].min()) if len(d) else None

    def _entries(self, ctx, bars, day) -> None:
        st = ctx.state
        watch = self.watch_for(day)
        plans = {}
        for s in watch:
            iid = s["ticker"]
            if iid not in bars or ctx.qty(iid) > 0 or iid in st.get("pos", {}):
                continue
            orh = float(bars[iid]["high"])
            trig = max(s["pivot"], orh)
            lod = float(bars[iid]["low"])
            if (trig - lod) / trig > s["adr"]:
                continue                                  # the day's low is already more than an ADR away
            stop = max(lod, trig * (1 - s["adr"]))
            eq = ctx.equity()
            fx = ctx.engine.fx
            risk_eur = eq * float(self.p.get("risk", 0.005))
            eur = min(risk_eur * trig / max(trig - stop, 1e-9), eq * float(self.p.get("max_weight", 0.20)))
            qty = fx.from_eur(eur, "USD") / trig
            if qty * trig < fx.from_eur(5.0, "USD"):
                continue
            ctx.place(iid, "buy", "stop", qty=qty, price=round(trig + 0.01, 2), tag=f"qm:entry {day.date()}",
                      expires=self.sessions.loc[day, "close"])   # live for that session only
            plans[iid] = {"adr": s["adr"], "pivot": s["pivot"], "orh": orh}
        st["plans"] = plans
        if watch:
            ctx.note(f"QM {day.date()}: {len(watch)} setups, buy stops on {', '.join(plans) or 'none'}")

    def _check_entries(self, ctx, bars, day) -> None:
        for iid, pl in list(ctx.state.get("plans", {}).items()):
            if ctx.qty(iid) > 0 or not any(o["inst"] == iid and o["tag"].startswith("qm:entry")
                                           for o in ctx.ledger.meta.get("orders", [])):
                continue
            lod = self._today_low(ctx, iid, day)
            trig = max(pl["pivot"], pl["orh"])
            if lod is not None and (trig - lod) / trig > pl["adr"]:
                ctx.cancel("qm:entry", iid)               # the low of the day moved too far below

    def on_fill(self, ctx, order, fill) -> None:
        iid, st = order["inst"], ctx.state
        if order["tag"].startswith("qm:entry"):
            pl = st.get("plans", {}).get(iid, {})
            sess, day = self._session(ctx.ts)
            # the low of the day known at the fill: earlier candles and this candle's open (its own low
            # may come after the fill)
            lod = self._today_low(ctx, iid, day, before=ctx.ts)
            bar = ctx.candle(iid)
            if bar is not None:
                lod = min(lod, float(bar["open"])) if lod is not None else float(bar["open"])
            adr = float(pl.get("adr", 0.05))
            stop = max(lod if lod is not None else fill.price * (1 - adr), fill.price * (1 - adr))
            stop = min(stop, fill.price * 0.999)
            st.setdefault("pos", {})[iid] = {"entry": fill.price, "day": str(day.date()), "closes": 0,
                                             "stop": stop, "trimmed": False}
            ctx.place(iid, "sell", "stop", qty=fill.qty, price=round(stop, 2), tag="qm:stop low of the day")
        elif order["tag"].startswith("qm:stop"):
            ctx.cancel("qm:", iid)
            st.get("pos", {}).pop(iid, None)
        elif order["tag"].startswith("qm:exit"):
            if ctx.qty(iid) <= 1e-9:
                ctx.cancel("qm:", iid)
                st.get("pos", {}).pop(iid, None)

    # after the close ---------------------------------------------------------------------------
    def _after_close(self, ctx, bars, day) -> None:
        st = ctx.state
        n_ma = int(self.p.get("trail_ma", 10))
        for iid, pos in list(st.get("pos", {}).items()):
            q = ctx.qty(iid)
            if q <= 1e-9:
                st["pos"].pop(iid, None)
                continue
            if str(day.date()) != pos["day"]:
                pos["closes"] += 1
            d = self.daily.get(iid)
            h = ctx.hist(iid)
            if d is None or h is None or not len(h):
                continue
            h = h[h.index.tz_convert("America/New_York").tz_localize(None).normalize() == day]
            if not len(h):
                continue
            close_today = float(h["close"].iloc[-1])      # the day's last candle closes at the close
            past = d[d.index < day]["close"]
            closes = pd.concat([past, pd.Series([close_today], index=[day])])
            ma = float(closes.iloc[-n_ma:].mean()) if len(closes) >= n_ma else None
            if ma is not None and close_today < ma:
                ctx.cancel("qm:", iid)
                ctx.place(iid, "sell", "market", qty=q, tag=f"qm:exit first close below the {n_ma}-day average")
                continue
            if not pos["trimmed"] and pos["closes"] >= int(self.p.get("trim_after_days", 3)):
                ctx.cancel("qm:stop", iid)
                part = q * float(self.p.get("trim_frac", 1 / 3))
                ctx.place(iid, "sell", "market", qty=part, tag="qm:exit sell a third after 3 days")
                pos["trimmed"] = True
                pos["stop"] = max(pos["stop"], pos["entry"])
                ctx.place(iid, "sell", "stop", qty=q - part, price=round(pos["stop"], 2), tag="qm:stop break even")
