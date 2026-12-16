"""Families of config/families.d/50_tasc_quantpedia.yaml: Ehlers' filters behave as filters, the rules
fire at the stated times, and the One Percent A Week bots follow their exits."""
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from quantdesk.bots import families as _families  # noqa: F401  (registers the functions)
from quantdesk.bots.families import tasc
from quantdesk.bots.generic import SIGNALS, WEIGHTS, Panel
from quantdesk.bots.runner import load_config, run_cycle
from quantdesk.config import CONFIG_DIR
from quantdesk.ledger import Ledger

from fakes import FamilySource

SRC = FamilySource()
NOW = pd.Timestamp("2026-11-28T00:00:00Z")
MINE = yaml.safe_load(open(CONFIG_DIR / "families.d" / "50_tasc_quantpedia.yaml"))["families"]


def _crypto(tf, days=400, sym="BTC/EUR"):
    return SRC.crypto(sym, tf, NOW - pd.Timedelta(days=days), NOW)


def test_filters_match_the_published_recursion():
    x = _crypto("1d")["close"]
    c2, c3 = tasc._coef(20)
    for fn, b, seed in ((tasc.highpass, ((1 + c2 - c3) / 4) * np.array([1, -2, 1]), 0),
                        (tasc.supersmoother, (1 - c2 - c3) / 2 * np.array([1, 1, 0]), 1),
                        (tasc.ultimate_smoother, None, 1)):
        if b is None:
            c1 = (1 + c2 - c3) / 4
            b = np.array([1 - c1, 2 * c1 - c2, -(c1 + c3)])
        v = x.to_numpy()
        y = v.copy() if seed else np.zeros(len(v))
        for i in range(4, len(v)):
            y[i] = b[0] * v[i] + b[1] * v[i - 1] + b[2] * v[i - 2] + c2 * y[i - 1] + c3 * y[i - 2]
        assert np.allclose(fn(x, 20).to_numpy(), y)


def test_linreg_and_channel_match_polyfit():
    df = _crypto("1d")
    sl, end = tasc._linreg(df["close"], 40)
    k = np.polyfit(np.arange(40), df["close"].to_numpy()[-40:], 1)
    assert sl.iloc[-1] == pytest.approx(k[0]) and end.iloc[-1] == pytest.approx(np.polyval(k, 39))
    _, up, lo = tasc._channel(df, 40)
    line = np.polyval(np.polyfit(np.arange(40), df["close"].to_numpy()[-41:-1], 1), np.arange(-1, 40))
    w = df.iloc[-42:-1]
    assert up.iloc[-1] == pytest.approx(line[-1] + (w["high"].to_numpy() - line).max() + (line[1] - line[0]))
    assert lo.iloc[-1] == pytest.approx(line[-1] - (line - w["low"].to_numpy()).max() + (line[1] - line[0]))


def test_clock_rules():
    h = _crypto("1h", 60)
    o = SIGNALS["qp_crypto_evening"](h, {}, {})
    assert set(o.index[o["entry"]].hour) == {20} and set(o.index[o["exit"]].hour) == {22}   # closes 21:00, 23:00
    q = _crypto("15m", 60)
    o = SIGNALS["btc_intraday_tsmom"](q, {}, {})
    ny = o.index[o["entry"]].tz_convert("America/New_York")
    assert len(ny) > 3 and set(ny.strftime("%H:%M")) == {"16:15"}                            # closes 16:30
    assert set(o.index[o["exit"]].tz_convert("America/New_York").strftime("%H:%M")) == {"16:45"}


def test_preholiday_only_around_holidays():
    d = _crypto("1d", 400)
    o = SIGNALS["qp_preholiday"](d, {}, {})
    _, win = tasc._holiday_window(f"{d.index[0]:%Y-%m-%d}", f"{d.index[-1]:%Y-%m-%d}")
    assert pd.Timestamp("2026-11-25") in win and pd.Timestamp("2026-11-27") in win and pd.Timestamp("2026-11-24") not in win
    assert o["entry"].any() and set(o.index[o["entry"]].tz_localize(None)) <= win


def test_prospect_theory_prefers_the_worst_gambles():
    idx = pd.date_range("2024-01-01", periods=500, tz="UTC")
    rng = np.random.default_rng(1)
    lott = rng.normal(0, .01, 500)
    frames = {}
    for i, n in enumerate("ABCD"):
        r = rng.normal(0, .01, 500) + (np.where(np.arange(500) % 60 == 5, -.4, .006) if n == "B" else 0)
        c = 100 * np.exp(np.cumsum(r + lott))
        frames[n] = pd.DataFrame({k: c for k in ("open", "high", "low", "close", "volume")}, index=idx)
    w = WEIGHTS["crypto_prospect_theory"](Panel(frames), {"k": 1}, {})
    assert w["B"].iloc[-1] == 1.0 and w.sum(axis=1).max() <= 1.0 and w.iloc[300].sum() == 0    # 53 weeks needed


def _daily(**cols):
    idx = pd.bdate_range(end="2026-11-18", periods=len(next(iter(cols.values()))))
    return Panel({k: pd.DataFrame({c: v for c in ("open", "high", "low", "close", "volume")}, index=idx) for k, v in cols.items()})


def test_etf_allocations():
    up, down = np.linspace(100, 200, 260), np.linspace(200, 100, 260)
    f = WEIGHTS["qp_qqq_btc_rotation"]
    assert f(_daily(QQQ=up, IBIT=up), {"order": ["IBIT", "QQQ"]}, {}).iloc[-1].to_dict() == pytest.approx({"QQQ": 0, "IBIT": 1})
    assert f(_daily(QQQ=down, IBIT=up), {"order": ["QQQ", "IBIT"]}, {}).iloc[-1]["IBIT"] == pytest.approx(1)
    assert f(_daily(QQQ=down, IBIT=down), {"order": ["QQQ", "IBIT"]}, {}).iloc[-1].sum() == 0
    g, wed = WEIGHTS["qp_gold_btc_momentum"], {"day": "2026-11-18"}
    assert g(_daily(IBIT=up, GLD=down), {"weeks": [8]}, wed).iloc[-1]["IBIT"] == 1
    assert g(_daily(IBIT=down, GLD=down), {"weeks": [8]}, wed).iloc[-1].sum() == 0
    assert g(_daily(IBIT=up, GLD=down), {"weeks": [8]}, {"day": "2026-11-17"}) is None
    noisy = up * np.exp(np.random.default_rng(0).normal(0, .04, 260))
    assert 0 < g(_daily(IBIT=noisy, GLD=down), {"weeks": [12], "vol_cap": .2}, wed).iloc[-1]["IBIT"] < 1
    r, flat = WEIGHTS["tasc_risk_on_off"], np.full(260, 15.0)
    base = {"SPY": up, "HYG": up, "IEF": np.full(260, 90.0), "^VIX": flat, "^VIX3M": flat + 2}
    assert r(_daily(**base), {}, {}).iloc[-1]["SPY"] == 1
    assert r(_daily(**{**base, "^VIX": flat + 5}), {}, {}).iloc[-1]["SPY"] == .5
    assert r(_daily(**{**base, "^VIX": flat + 5, "SPY": down}), {}, {}).iloc[-1]["SPY"] == 0


class WeekSource(FamilySource):
    """TQQQ opens the week at 100 and follows `path`: {(session number, candle number): price from there on}."""

    def __init__(self, path):
        super().__init__()
        self.path = path

    def stocks(self, tickers, timeframe, since, now):
        days = self._sched().loc["2026-11-02":"2026-11-06"]
        rows, px, stamps = [], 100.0, []
        for k, (_, s) in enumerate(days.iterrows()):
            for j in range(78):
                o = px
                px = self.path.get((k, j), px)
                rows.append((o, max(o, px), min(o, px), px, 1000.0))
                stamps.append(s["open"] + pd.Timedelta(minutes=5 * j))
        df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"], index=pd.DatetimeIndex(stamps))
        return {t: df[(df.index >= since) & (df.index + pd.Timedelta(minutes=5) <= now)] for t in tickers}


def _week(tmp_path, bot, path):
    cfg = load_config()
    cfg["bots"] = {bot: cfg["bots"][bot]}
    cfg["start"], cfg["end"] = "2026-11-02T00:00:00Z", None
    s = run_cycle(tmp_path / "bots", now=pd.Timestamp("2026-11-07T00:00:00Z"), source=WeekSource(path), cfg=cfg, cache_dir="")
    assert not s["errors"], s["errors"]
    f = tmp_path / "bots" / "fills.csv"
    f = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["side", "price", "tag", "ts"])
    return f.reset_index(drop=True)


DIP, ADA = "tasc_one_percent_week.TQQQ", "tasc_one_percent_week_adaptive.TQQQ"


def test_dip_target_next_day(tmp_path):
    f = _week(tmp_path, DIP, {(0, 10): 98.8, (0, 20): 101.5, (1, 5): 100.2})       # +1% is not sold on day one...
    assert list(f["side"]) == ["buy", "sell"] and f["price"][0] == pytest.approx(99.0)
    assert f["ts"][1].startswith("2026-11-03") and f["price"][1] >= 99.0 * 1.01 - 1e-9   # ...but on day two


def test_dip_breakeven_and_week_end(tmp_path):
    f = _week(tmp_path / "a", DIP, {(0, 10): 98.0, (2, 5): 99.5})
    assert f["price"][1] == pytest.approx(99.0) and f["ts"][1].startswith("2026-11-04")
    f = _week(tmp_path / "b", DIP, {(0, 10): 98.0})
    assert "week's close" in f["tag"][1] and f["ts"][1].startswith("2026-11-06")
    assert len(_week(tmp_path / "c", DIP, {(0, 10): 99.5})) == 0


def test_adaptive_exits(tmp_path):
    f = _week(tmp_path / "stop", ADA, {(0, 10): 97.0})
    assert "stop" in f["tag"][1] and f["price"][1] == pytest.approx(98.5, rel=2e-3)
    f = _week(tmp_path / "cut", ADA, {(0, 10): 99.0, (1, 5): 103.0})               # no gain on day one: target 2.5%
    assert "target" in f["tag"][1] and f["price"][1] == pytest.approx(102.5, rel=2e-3)
    f = _week(tmp_path / "fade", ADA, {(0, 10): 102.5, (1, 5): 102.0})
    assert "momentum failure" in f["tag"][1] and f["ts"][1].startswith("2026-11-03")
    f = _week(tmp_path / "up", ADA, {(0, 10): 102.5, (1, 5): 107.5, (2, 5): 109.0})  # raised: not sold at +7.5%
    assert f["price"][1] == pytest.approx(108.18, rel=2e-3) and f["ts"][1].startswith("2026-11-04")


def test_batch_runs_and_resumes(tmp_path):
    """All bots run without errors, and two cycles give the same ledgers as one."""
    cfg = load_config()
    cfg["bots"] = {b: s for b, s in cfg["bots"].items() if s["family"] in MINE}
    assert len(cfg["bots"]) == 154 and len(MINE) == 24
    cfg["start"], cfg["end"] = "2026-10-12T17:00:00Z", None
    one, two = tmp_path / "one", tmp_path / "two"
    end = pd.Timestamp("2026-11-28T00:02:00Z")
    s = run_cycle(one, now=end, source=FamilySource(), cfg=cfg, cache_dir="")
    assert not s["errors"], s["errors"][:5]
    for t in ("2026-11-06T20:57:00Z", "2026-11-09T14:37:00Z"):
        assert not run_cycle(two, now=pd.Timestamp(t), source=FamilySource(), cfg=cfg, cache_dir="")["errors"]
    run_cycle(two, now=end, source=FamilySource(), cfg=cfg, cache_dir="")
    traded = set()
    for b in cfg["bots"]:
        a, c = (Ledger.from_dict(json.loads((d / "ledgers" / f"{b}.json").read_text())) for d in (one, two))
        assert a.verify()[0] and a.cash.get("EUR", 0) > -1e-6 and all(p.qty > -1e-9 for p in a.positions.values()), b
        assert a.cash.get("EUR") == pytest.approx(c.cash.get("EUR"), abs=1e-3), b
        if a.positions or a.costs and sum(a.costs.values()):
            traded.add(cfg["bots"][b]["family"])
    assert len(traded) >= 22, set(MINE) - traded
