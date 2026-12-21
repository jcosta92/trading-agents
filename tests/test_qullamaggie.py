"""Qullamaggie breakout bots (added 21 Dec 2026): the evening scan and the trade management."""
import numpy as np
import pandas as pd
import pytest

from quantdesk.bots.families import qullamaggie as qm

P = {"top_pct": 0.02, "min_move": 0.30, "max_pullback": 0.25, "min_base_days": 10, "max_base_days": 42,
     "pivot_days": 10, "min_price": 5.0, "min_dollar_volume": 1e6, "risk": 0.005, "max_weight": 0.20,
     "trim_after_days": 3, "trim_frac": 1 / 3, "trail_ma": 10}


def _days(n, end="2026-11-20"):
    import exchange_calendars as xcals
    s = xcals.get_calendar("XNYS").schedule
    return s.index[s.index <= pd.Timestamp(end)][-n:]


def _flat(idx, price, seed, vol=0.01):
    rng = np.random.default_rng(seed)
    c = price * np.exp(np.cumsum(rng.normal(0, vol, len(idx))))
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6}, index=idx)


def _setup(idx):
    """Flat until 70 days before the end, +60% in 15 days, drifting up to a high 20 days before the end,
    then a base with higher lows that tightens just under the last two weeks' high."""
    n = len(idx)
    c = np.full(n, 20.0)
    run = slice(n - 70, n - 55)
    c[run] = np.linspace(20.0, 32.0, 15)
    c[n - 55:n - 20] = np.linspace(32.0, 33.0, 35)
    base = np.linspace(32.8, 34.0, 20)
    c[n - 20:] = base
    hi, lo = c * 1.012, c * 0.988
    hi[n - 20] = 34.5                                   # the base's high stays the 34ish peak
    lo[-5:] = c[-5:] * 0.996                            # tight last week, higher lows
    hi[-5:] = c[-5:] * 1.004
    return pd.DataFrame({"open": c, "high": hi, "low": lo, "close": c, "volume": 2e6}, index=idx)


def test_scan_finds_a_base_after_a_big_move_and_nothing_in_flat_stocks():
    idx = _days(200)
    daily = {f"F{i}": _flat(idx, 30.0, i, 0.004) for i in range(60)}
    daily["LEAD"] = _setup(idx)
    out = qm.scan(daily, P)
    last = out.get(idx[-1], [])
    assert [s["ticker"] for s in last] == ["LEAD"]
    s = last[0]
    assert s["pivot"] == pytest.approx(daily["LEAD"]["high"].iloc[-10:].max())
    assert 10 <= s["base_days"] <= 42 and s["adr"] > 0
    assert not any(x["ticker"] != "LEAD" for v in out.values() for x in v)


def test_scan_uses_only_data_up_to_each_evening():
    idx = _days(200)
    daily = {f"F{i}": _flat(idx, 30.0, i, 0.02) for i in range(60)}
    daily["LEAD"] = _setup(idx)
    full = qm.scan(daily, P)
    for cut in (idx[-1], idx[-8], idx[-30]):
        part = qm.scan({t: d[d.index <= cut] for t, d in daily.items()}, P)
        assert part.get(cut, []) == full.get(cut, [])


def test_no_setup_without_the_prior_move():
    idx = _days(200)
    daily = {f"F{i}": _flat(idx, 30.0, i, 0.004) for i in range(60)}
    d = _setup(idx)
    d.iloc[:-60] = d.iloc[-60:-59].to_numpy()          # no run-up: already at 32 two months before
    daily["LEAD"] = d
    assert not qm.scan(daily, P).get(idx[-1])


# ------------------------------------------------------------------------------------ trade management
def _engine(tickers):
    from quantdesk.bots.engine import BotEngine
    from quantdesk.bots.runner import _sessions, _us_market, load_config
    from quantdesk.config import load_venues
    from quantdesk.costs import CostModel
    from quantdesk.ledger import FxRates
    markets = {}
    cfg = load_config()
    for t in tickers:
        _us_market(markets, cfg, t)
    return BotEngine(markets, CostModel(load_venues()), FxRates(1.16)), _sessions


def _hourly(days, path):
    """60-minute candles 9:30 ... 15:30 New York time; `path(day_i, hour_i)` gives (open, high, low, close)."""
    rows, idx = [], []
    for i, d in enumerate(days):
        for k in range(7):
            o = pd.Timestamp(d).tz_localize("America/New_York") + pd.Timedelta(hours=9, minutes=30) + pd.Timedelta(hours=k)
            idx.append(o.tz_convert("UTC"))
            rows.append(path(i, k))
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=pd.DatetimeIndex(idx)).assign(volume=1e5)


def _run(path, ma=10, n_days=8):
    from quantdesk.ledger import Ledger
    days = _days(n_days + 30, "2026-12-01")
    trade_days = days[-n_days:]
    bot = qm.QullamaggieBreakoutBot("qm", {"params": {**P, "trail_ma": ma}})
    eng, sessions = _engine(["LEAD"])
    t0 = pd.Timestamp(trade_days[0]).tz_localize("America/New_York").tz_convert("UTC")
    bot.sessions = sessions(t0, t0 + pd.Timedelta(days=20))
    # daily history: closes at 100 before the test days (so the averages sit at 100)
    hist = days[:-n_days]
    bot.daily = {"LEAD": pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1e6},
                                      index=pd.DatetimeIndex(hist))}
    bot.setups = {pd.Timestamp(hist[-1]): [{"ticker": "LEAD", "pivot": 101.0, "adr": 0.05, "peak": 105.0, "base_days": 15}]}
    bot.universe = ["LEAD"]
    led = Ledger("qm", 5000.0)
    eng.run(bot, led, {"LEAD": _hourly(trade_days, path)}, t0 - pd.Timedelta(hours=1), t0 + pd.Timedelta(days=30))
    return eng.fills, led, trade_days


def test_breakout_entry_stop_at_low_of_day_and_risk_sizing():
    def path(i, k):
        if i == 0:
            return [(100.0, 100.6, 99.5, 100.4), (100.4, 102.0, 100.2, 101.8)][min(k, 1)] if k < 2 else (101.8, 102.5, 101.5, 102.2)
        return (102.2 + i, 103.0 + i, 101.8 + i, 102.6 + i)
    fills, led, days = _run(path, n_days=1)                # the entry day only
    buy = fills[0]
    # first hour: ORH 100.6 < pivot 101 -> buy stop at 101.01, filled in the 10:30 candle
    assert buy.side == "buy" and buy.price == pytest.approx(101.01 * (1 + 3e-4 + 2e-4), rel=1e-6)
    stop = [o for o in led.meta["orders"] if o["tag"].startswith("qm:stop")]
    assert stop and stop[0]["price"] == pytest.approx(99.5)            # low of the day known at the fill
    # 0.5% risk with a 1.5% stop would be a 33% position: capped at 20% of equity
    assert buy.qty * 101.01 / 1.16 == pytest.approx(0.20 * 5000, rel=0.01)
    assert buy.qty * (101.01 - 99.5) / 1.16 < 5000 * 0.005


def test_third_sold_after_three_closes_then_break_even_stop():
    def path(i, k):
        if i == 0:
            return (100.0, 100.6, 99.5, 100.4) if k == 0 else (100.4, 102.0, 100.2, 101.8)
        return (101.8 + i, 102.5 + i, 101.5 + i, 102.2 + i)
    fills, led, days = _run(path)
    sells = [f for f in fills if f.side == "sell"]
    assert sells and "third" in sells[0].tag
    assert sells[0].qty == pytest.approx(fills[0].qty / 3, rel=1e-6)
    # sold at the open after the third close (day index 3 -> sold on day 4's open)
    assert pd.Timestamp(sells[0].ts).tz_convert("America/New_York").date() == days[4].date()
    stop = [o for o in led.meta["orders"] if o["tag"].startswith("qm:stop")]
    assert stop[0]["price"] == pytest.approx(round(fills[0].price, 2), abs=0.011)


def test_first_close_below_the_average_sells_everything():
    def path(i, k):
        if i == 0:
            return (100.0, 100.6, 99.5, 100.4) if k == 0 else (100.4, 102.0, 100.2, 101.8)
        if i == 1:
            return (101.8, 102.0, 101.0, 101.5)
        return (99.9, 100.2, 99.6, 99.8)                 # day 2 closes 99.8, below the 10-day average
    fills, led, days = _run(path)
    sells = [f for f in fills if f.side == "sell"]
    assert len(sells) == 1 and "below the 10-day" in sells[0].tag
    assert sells[0].qty == pytest.approx(fills[0].qty)
    assert pd.Timestamp(sells[0].ts).tz_convert("America/New_York").date() == days[3].date()


def test_no_entry_when_the_low_of_the_day_is_more_than_an_adr_away():
    def path(i, k):
        if i == 0:
            return (100.0, 100.6, 95.0, 100.4) if k == 0 else (100.4, 102.0, 100.2, 101.8)   # 6% below 101
        return (102.0, 102.5, 101.5, 102.2)
    fills, led, days = _run(path)
    assert not fills


def test_runs_in_cycles_like_one_pass(tmp_path, monkeypatch):
    import json
    from fakes import FamilySource
    from quantdesk.bots import runner
    uni = tmp_path / "uni.json"
    uni.write_text(json.dumps({"tickers": [f"T{i}" for i in range(40)]}))
    monkeypatch.setattr(runner, "QM_UNIVERSE", uni)
    cfg = runner.load_config()
    cfg["bots"] = {b: s for b, s in cfg["bots"].items() if b.startswith("qullamaggie_breakout")}
    one = runner.run_cycle(tmp_path / "a", now=pd.Timestamp("2026-11-20T22:00Z"), source=FamilySource(), cfg=cfg)
    assert not one["errors"], one["errors"]
    for now in ("2026-10-20T22:00Z", "2026-11-02T15:47Z", "2026-11-20T22:00Z"):
        many = runner.run_cycle(tmp_path / "b", now=pd.Timestamp(now), source=FamilySource(), cfg=cfg)
        assert not many["errors"], many["errors"]
    for b in cfg["bots"]:
        assert one["bots"][b]["equity_eur"] == pytest.approx(many["bots"][b]["equity_eur"], rel=1e-9)


def test_entry_orders_expire_with_their_day_even_without_a_last_candle():
    def path(i, k):
        return (100.0, 100.6, 99.5, 100.4)                # never reaches the 101 trigger on day 0
    from quantdesk.ledger import Ledger
    days = _days(31, "2026-12-01")
    trade_days = days[-1:]
    bot = qm.QullamaggieBreakoutBot("qm", {"params": {**P, "trail_ma": 10}})
    eng, sessions = _engine(["LEAD"])
    t0 = pd.Timestamp(trade_days[0]).tz_localize("America/New_York").tz_convert("UTC")
    bot.sessions = sessions(t0, t0 + pd.Timedelta(days=20))
    hist = days[:-1]
    bot.daily = {"LEAD": pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1e6},
                                      index=pd.DatetimeIndex(hist))}
    bot.setups = {pd.Timestamp(hist[-1]): [{"ticker": "LEAD", "pivot": 101.0, "adr": 0.05, "peak": 105.0, "base_days": 15}]}
    bot.universe = ["LEAD"]
    led = Ledger("qm", 5000.0)
    c = _hourly(trade_days, path).iloc[:3]                # the day's later candles are missing
    nxt = bot.sessions.index[bot.sessions.index > trade_days[0]][0]
    gap = _hourly([nxt], lambda i, k: (103.0, 104.0, 102.5, 103.5))   # next day opens above the trigger
    eng.run(bot, led, {"LEAD": pd.concat([c, gap])}, t0 - pd.Timedelta(hours=1), t0 + pd.Timedelta(days=30))
    assert not eng.fills                                  # yesterday's buy stop did not fill on today's gap
