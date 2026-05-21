# -*- coding: utf-8 -*-
"""
三因子宽基 ETF 策略 (TFQS) — Baostock + Backtrader

因子1：PE 历史分位数（经 5 年期定存利率 proxy 调整）
因子2：质量评分（成分股 ROE + PEG 中位数）
因子3：流动性评分（M1-M2 剪刀差 + 两市成交额；北向暂无数据源时中性）

标的 ETF（回测用对应指数日线 /1000 近似价格）：
  510300 沪深300 | 510500 中证500 | 159915 创业板 | 588000 科创50

运行:
  pip install baostock backtrader pandas numpy
  python tfqs_backtrader.py
  python tfqs_backtrader.py --trades-only --max-stocks 40
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import backtrader as bt
import baostock as bs
import numpy as np
import pandas as pd

from hs300_pe_backtrader import (
    AShareCommission,
    BaostockSession,
    CACHE_DIR,
    INITIAL_CASH,
    MIN_PE_DAYS,
    OPEN_EXEC_BUFFER,
    TRADING_DAYS_PER_YEAR,
    _result_to_df,
    calc_annualized_return,
    calc_percentile,
    fetch_kline_daily,
    fetch_stock_pe_series,
    scale_index_prices_to_etf_like,
    slice_pe_window,
)

# =============================================================================
# ETF / 指数配置
# =============================================================================
ETF_UNIVERSE: Dict[str, dict] = {
    "hs300": {
        "name": "沪深300",
        "etf": "sh.510300",
        "index": "sh.000300",
        "constituent_query": "hs300",
        "max_weight": 0.50,
        "price_scale": 1000.0,
    },
    "zz500": {
        "name": "中证500",
        "etf": "sh.510500",
        "index": "sh.000905",
        "constituent_query": "zz500",
        "max_weight": 0.30,
        "price_scale": 1000.0,
    },
    "cyb": {
        "name": "创业板",
        "etf": "sz.159915",
        "index": "sz.399006",
        "constituent_query": "gem",
        "max_weight": 0.35,
        "price_scale": 100.0,
    },
    "kcb": {
        "name": "科创50",
        "etf": "sh.588000",
        "index": "sh.000688",
        "constituent_query": "kcb",
        "max_weight": 0.30,
        "price_scale": 100.0,
    },
}

TFQS_PARAMS = {
    "pe_buy_threshold": 30.0,
    "pe_sell_threshold": 70.0,
    "pe_extreme_buy": 10.0,
    "pe_extreme_sell": 90.0,
    "quality_min_score": 40.0,
    "lookback_years": 10,
    "use_rate_adjustment": True,
}

QUALITY_WEIGHTS = {"roe": 0.40, "peg": 0.35, "growth": 0.25}
LIQUIDITY_WEIGHTS = {"m1m2": 0.40, "turnover": 0.35, "north": 0.25}

BACKTEST_START = "2015-01-01"
BACKTEST_END = None
REBALANCE_TIME = "09:35"
MAX_CONSTITUENTS: Optional[int] = None
CONSTITUENT_QUERY_DATE = "2024-01-02"
# 指数典型基本面（用于 --fast-quality，避免杜邦接口过慢）
INDEX_QUALITY_DEFAULTS: Dict[str, Tuple[float, float, float]] = {
    "hs300": (11.0, 8.0, 12.0),   # roe%, growth%, pe
    "zz500": (9.0, 5.0, 22.0),
    "cyb": (14.0, 12.0, 35.0),
    "kcb": (8.0, 15.0, 45.0),
}


def _pe_cache_path(key: str) -> str:
    return os.path.join(CACHE_DIR, f"tfqs_pe_{key}.csv")


def _quality_cache_path(key: str) -> str:
    return os.path.join(CACHE_DIR, f"tfqs_quality_{key}.csv")


MACRO_CACHE = os.path.join(CACHE_DIR, "tfqs_macro_daily.csv")
TARGETS_CACHE = os.path.join(CACHE_DIR, "tfqs_daily_targets.csv")
# Backtrader 通过 params 传大型 DataFrame 可能失效，用模块级运行时上下文
STRATEGY_RUNTIME: Dict[str, object] = {}


# =============================================================================
# 成分股
# =============================================================================
def fetch_constituents(query_type: str, as_of_date: str = CONSTITUENT_QUERY_DATE) -> List[str]:
    if query_type == "hs300":
        rs = bs.query_hs300_stocks(date=as_of_date)
    elif query_type == "zz500":
        rs = bs.query_zz500_stocks(date=as_of_date)
    elif query_type == "gem":
        rs = bs.query_all_stock(day=as_of_date)
        df = _result_to_df(rs)
        return [c for c in df["code"] if c.startswith("sz.300")][:80]
    elif query_type == "kcb":
        rs = bs.query_all_stock(day=as_of_date)
        df = _result_to_df(rs)
        return [c for c in df["code"] if c.startswith("sh.688")][:80]
    else:
        raise ValueError(query_type)
    df = _result_to_df(rs)
    return df["code"].tolist()


def build_index_median_pe(
    key: str,
    start_date: str,
    end_date: str,
    use_cache: bool = True,
) -> pd.Series:
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = _pe_cache_path(key)
    if use_cache and os.path.isfile(cache):
        cached = pd.read_csv(cache, parse_dates=["date"], index_col="date").iloc[:, 0].astype(float)
        s = cached.loc[(cached.index >= pd.Timestamp(start_date)) & (cached.index <= pd.Timestamp(end_date))]
        if len(s) >= MIN_PE_DAYS:
            print(f"  [缓存] {key} PE {len(s)} 条")
            return s

    cfg = ETF_UNIVERSE[key]
    codes = fetch_constituents(cfg["constituent_query"])
    if MAX_CONSTITUENTS:
        codes = codes[: MAX_CONSTITUENTS]

    pe_list: List[pd.Series] = []
    total = len(codes)
    print(f"  下载 {cfg['name']} 成分 PE ({total} 只)...")
    for i, code in enumerate(codes, 1):
        try:
            s = fetch_stock_pe_series(code, start_date, end_date)
            if not s.empty:
                pe_list.append(s)
        except Exception:
            pass
        if i % 20 == 0 or i == total:
            print(f"    进度 {i}/{total}")

    if not pe_list:
        raise RuntimeError(f"{key} 无 PE 数据")
    median_pe = pd.concat(pe_list, axis=1).median(axis=1).dropna().sort_index()
    median_pe.to_frame("pe").to_csv(cache)
    print(f"  [已缓存] {cache}")
    return median_pe


# =============================================================================
# 宏观 / 利率（流动性因子 + 利率调整 PE）
# =============================================================================
def build_macro_daily(start_date: str, end_date: str, use_cache: bool = True) -> pd.DataFrame:
    if use_cache and os.path.isfile(MACRO_CACHE):
        try:
            m = pd.read_csv(MACRO_CACHE, index_col=0, parse_dates=True)
            m.index = pd.to_datetime(m.index)
            m = m.loc[(m.index >= pd.Timestamp(start_date)) & (m.index <= pd.Timestamp(end_date))]
            if len(m) > 252:
                print(f"  [缓存] 宏观 {len(m)} 条")
                return m
        except (ValueError, KeyError):
            os.remove(MACRO_CACHE)

    # M1-M2 同比差（月频 → 日频）
    rs = bs.query_money_supply_data_month(
        start_date=pd.Timestamp(start_date).strftime("%Y-%m"),
        end_date=pd.Timestamp(end_date).strftime("%Y-%m"),
    )
    ms = _result_to_df(rs)
    ms["date"] = pd.to_datetime(ms["statYear"] + "-" + ms["statMonth"].str.zfill(2) + "-01")
    ms["m1_yoy"] = pd.to_numeric(ms["m1YOY"], errors="coerce")
    ms["m2_yoy"] = pd.to_numeric(ms["m2YOY"], errors="coerce")
    ms["m1m2_gap"] = ms["m1_yoy"] - ms["m2_yoy"]

    # 5 年期定存利率作 10 年期国债 proxy
    rs2 = bs.query_deposit_rate_data(start_date=start_date, end_date=end_date)
    dep = _result_to_df(rs2)
    dep["date"] = pd.to_datetime(dep["pubDate"])
    dep["yield_5y"] = pd.to_numeric(dep["fixedDepositRate5Year"], errors="coerce") / 100.0

    # 两市成交额（上证 + 深证指数 amount，亿元）
    sh = fetch_kline_daily("sh.000001", start_date, end_date, fields="date,amount")
    sz = fetch_kline_daily("sz.399001", start_date, end_date, fields="date,amount")
    turnover = (sh["amount"].astype(float) + sz["amount"].astype(float)) / 1e8

    daily_idx = pd.date_range(start_date, end_date, freq="B")
    macro = pd.DataFrame(index=daily_idx)
    macro["m1m2_gap"] = ms.set_index("date")["m1m2_gap"].reindex(daily_idx, method="ffill")
    macro["bond_yield"] = dep.set_index("date")["yield_5y"].reindex(daily_idx, method="ffill")
    macro["turnover"] = turnover.reindex(daily_idx, method="ffill")
    macro["bond_yield"] = macro["bond_yield"].ffill().fillna(0.03)
    macro["m1m2_gap"] = macro["m1m2_gap"].fillna(0)
    macro["turnover"] = macro["turnover"].fillna(macro["turnover"].median())

    macro.to_csv(MACRO_CACHE)
    print(f"  [已缓存] 宏观 {len(macro)} 条")
    return macro


def rate_adjust_pe(pe: float, yield_now: float, yield_hist_avg: float) -> float:
    if yield_now <= 0 or yield_hist_avg <= 0:
        return pe
    adj = yield_hist_avg / yield_now
    adj = max(0.5, min(2.0, adj))
    return pe * adj


def build_adjusted_pe_series(pe_series: pd.Series, macro: pd.DataFrame) -> pd.Series:
    """
    利率调整 PE：当日 PE × (近10年均利率 / 当日利率)。
    用 rolling 均利率，避免 expanding 导致全序列同比例缩放、分位数塌缩到 50% 附近。
    """
    pe = pe_series.sort_index().astype(float)
    y = macro["bond_yield"].reindex(pe.index, method="ffill").astype(float)
    roll = int(TFQS_PARAMS["lookback_years"] * TRADING_DAYS_PER_YEAR)
    avg_y = y.rolling(window=roll, min_periods=60).mean().fillna(0.035)
    factor = (avg_y / y.replace(0, np.nan)).clip(0.5, 2.0).fillna(1.0)
    return (pe * factor).dropna()


def rolling_pe_percentile_series(
    pe_series: pd.Series,
    macro: pd.DataFrame,
    lookback_years: int,
    use_rate_adjustment: bool,
) -> pd.Series:
    """预计算每个交易日的 PE 分位数（供回测快速查表）。"""
    if use_rate_adjustment:
        pe_use = build_adjusted_pe_series(pe_series, macro)
    else:
        pe_use = pe_series.sort_index().astype(float)

    lookback = int(lookback_years * TRADING_DAYS_PER_YEAR)
    vals = pe_use.values
    idx = pe_use.index
    out = np.full(len(vals), 50.0)
    for i in range(len(vals)):
        if i < 60:
            continue
        start = max(0, i - lookback)
        window = vals[start : i + 1]
        out[i] = (window < vals[i]).sum() / len(window) * 100.0
    return pd.Series(out, index=idx)


def build_adjusted_pe_percentile(
    pe_series: pd.Series,
    macro: pd.DataFrame,
    as_of: pd.Timestamp,
    lookback_years: int,
    use_rate_adjustment: bool,
) -> Tuple[float, float]:
    pct_series = rolling_pe_percentile_series(
        pe_series, macro, lookback_years, use_rate_adjustment
    )
    as_of = pd.Timestamp(as_of)
    pct = float(pct_series.asof(as_of)) if pd.notna(pct_series.asof(as_of)) else 50.0
    raw = float(pe_series.asof(as_of)) if pd.notna(pe_series.asof(as_of)) else float("nan")
    return pct, raw


# =============================================================================
# 因子2：质量（ROE + PEG，成分股中位数，季频→日频）
# =============================================================================
def _score_roe(roe: float) -> float:
    if roe >= 20:
        return 100.0
    if roe >= 15:
        return 80.0
    if roe >= 10:
        return 60.0
    if roe >= 5:
        return 40.0
    if roe >= 0:
        return 20.0
    return 0.0


def _score_peg(peg: float) -> float:
    if peg <= 0.5:
        return 100.0
    if peg <= 1.0:
        return 80.0
    if peg <= 1.5:
        return 60.0
    if peg <= 2.0:
        return 40.0
    if peg <= 3.0:
        return 20.0
    return 0.0


def _score_growth(g: float) -> float:
    if g >= 20:
        return 100.0
    if g >= 15:
        return 80.0
    if g >= 10:
        return 60.0
    if g >= 5:
        return 40.0
    if g >= 0:
        return 20.0
    return 0.0


def _normalize_dupont_ratio(x: float, as_percent: bool = True) -> float:
    """Baostock 杜邦 ROE/净利增速多为小数（0.12=12%），统一为百分数刻度。"""
    if pd.isna(x):
        return 10.0
    v = float(x)
    if as_percent and abs(v) <= 1.5:
        v *= 100.0
    return v


def _quality_score_from_medians(roe_pct: float, growth_pct: float, pe_median: float) -> float:
    peg = pe_median / max(growth_pct, 1.0)
    return (
        _score_roe(roe_pct) * QUALITY_WEIGHTS["roe"]
        + _score_peg(peg) * QUALITY_WEIGHTS["peg"]
        + _score_growth(growth_pct) * QUALITY_WEIGHTS["growth"]
    )


def build_quality_daily_fast(key: str, start_date: str, end_date: str) -> pd.Series:
    """用指数典型 ROE/增速/PE 生成质量分（不调用杜邦，回测更快）。"""
    roe, growth, pe = INDEX_QUALITY_DEFAULTS.get(key, (10.0, 8.0, 15.0))
    score = _quality_score_from_medians(roe, growth, pe)
    daily_idx = pd.date_range(start_date, end_date, freq="B")
    return pd.Series(score, index=daily_idx)


def build_quality_daily(
    key: str,
    pe_series: pd.Series,
    start_date: str,
    end_date: str,
    use_cache: bool = True,
    fast: bool = False,
) -> pd.Series:
    if fast:
        q = build_quality_daily_fast(key, start_date, end_date)
        q.to_frame("quality").to_csv(_quality_cache_path(key))
        print(f"  [快速] {key} 质量分={q.iloc[0]:.0f}")
        return q
    cache = _quality_cache_path(key)
    if use_cache and os.path.isfile(cache):
        try:
            q = pd.read_csv(cache, index_col=0, parse_dates=True).iloc[:, 0].astype(float)
            q.index = pd.to_datetime(q.index)
            q = q.loc[(q.index >= pd.Timestamp(start_date)) & (q.index <= pd.Timestamp(end_date))]
            if len(q) > 100 and q.median() >= TFQS_PARAMS["quality_min_score"]:
                print(f"  [缓存] {key} 质量分 {len(q)} 条 (中位 {q.median():.0f})")
                return q
            os.remove(cache)
        except (ValueError, KeyError):
            os.remove(cache)

    codes = fetch_constituents(ETF_UNIVERSE[key]["constituent_query"])
    cap = MAX_CONSTITUENTS or 12
    codes = codes[:cap]

    years = range(pd.Timestamp(start_date).year, pd.Timestamp(end_date).year + 1)
    records = []
    for code in codes:
        for year in years:
            try:
                rs = bs.query_dupont_data(code=code, year=year, quarter=4)
                df = _result_to_df(rs)
                if df.empty:
                    continue
                roe = _normalize_dupont_ratio(
                    pd.to_numeric(df["dupontROE"], errors="coerce").iloc[0]
                )
                growth = _normalize_dupont_ratio(
                    pd.to_numeric(df.get("dupontNitogr", pd.Series([0.08])), errors="coerce").iloc[0]
                )
                pe_at = float(pe_series[pe_series.index.year == year].median()) if (pe_series.index.year == year).any() else 15.0
                records.append({"year": year, "roe": roe, "growth": growth, "pe": pe_at})
            except Exception:
                continue

    daily_idx = pd.date_range(start_date, end_date, freq="B")
    if not records:
        q = pd.Series(55.0, index=daily_idx)
    else:
        rdf = pd.DataFrame(records)
        yearly_q: Dict[int, float] = {}
        for year, grp in rdf.groupby("year"):
            med = {"roe": grp["roe"].median(), "growth": grp["growth"].median(), "pe": grp["pe"].median()}
            yearly_q[int(year)] = _quality_score_from_medians(med["roe"], med["growth"], med["pe"])

        q = pd.Series(
            [yearly_q.get(dt.year, 55.0) for dt in daily_idx],
            index=daily_idx,
        )

    q.to_frame("quality").to_csv(cache)
    print(f"  [已缓存] {key} 质量分 中位={q.median():.0f}")
    return q


# =============================================================================
# 因子3：流动性评分
# =============================================================================
def liquidity_score_row(m1m2: float, turnover: float, north_neutral: float = 50.0) -> float:
    if m1m2 >= 5:
        s_m = 100.0
    elif m1m2 >= 0:
        s_m = 70.0 + m1m2 * 6.0
    elif m1m2 >= -5:
        s_m = 40.0 + m1m2 * 6.0
    else:
        s_m = max(0.0, 20.0 + (m1m2 + 10) * 4.0)
    s_m = min(100.0, max(0.0, s_m))

    if turnover >= 15000:
        s_t = 100.0
    elif turnover >= 10000:
        s_t = 70.0
    elif turnover >= 6000:
        s_t = 40.0
    else:
        s_t = 20.0

    return (
        s_m * LIQUIDITY_WEIGHTS["m1m2"]
        + s_t * LIQUIDITY_WEIGHTS["turnover"]
        + north_neutral * LIQUIDITY_WEIGHTS["north"]
    )


def quality_adjustment(score: float) -> float:
    if score >= 80:
        return 1.20
    if score >= 60:
        return 1.10
    if score >= 40:
        return 1.00
    if score >= 20:
        return 0.80
    return 0.60


def liquidity_adjustment(score: float) -> float:
    if score >= 80:
        return 1.15
    if score >= 60:
        return 1.05
    if score >= 40:
        return 0.95
    return 0.80


def position_from_pe_percentile(pct: float, p: dict) -> float:
    """PE 分位 → 基础仓位 [0, max_weight]；高估区间返回 0。"""
    if pct <= p["pe_extreme_buy"]:
        return 1.0
    if pct <= p["pe_buy_threshold"]:
        ratio = (pct - p["pe_extreme_buy"]) / (p["pe_buy_threshold"] - p["pe_extreme_buy"])
        return 1.0 - ratio
    if pct < p["pe_sell_threshold"]:
        return 0.0
    return 0.0


def precompute_daily_targets(
    master_idx: pd.DatetimeIndex,
    pe_map: Dict[str, pd.Series],
    quality_map: Dict[str, pd.Series],
    macro: pd.DataFrame,
    active_keys: List[str],
    p: dict,
    use_cache: bool = True,
) -> pd.DataFrame:
    """预计算全部标的、全部交易日的目标仓位（避免在 next() 里重复算导致极慢/不交易）。"""
    os.makedirs(CACHE_DIR, exist_ok=True)
    if use_cache and os.path.isfile(TARGETS_CACHE):
        try:
            cached = pd.read_csv(TARGETS_CACHE, index_col=0, parse_dates=True)
            cached.index = pd.to_datetime(cached.index)
            cached = cached.reindex(master_idx, method="ffill").fillna(0.0)
            wcols = [c for c in cached.columns if c.startswith("w_")]
            has_signal = wcols and float(cached[wcols].sum(axis=1).max()) > 0.01
            if len(cached) == len(master_idx) and has_signal:
                print(f"  [缓存] 日度目标仓位 {len(cached)} 条")
                return cached
            os.remove(TARGETS_CACHE)
        except (ValueError, KeyError):
            os.remove(TARGETS_CACHE)

    print("  预计算三因子目标仓位（约 1～3 分钟）...")
    pct_cache = {
        k: rolling_pe_percentile_series(
            pe_map[k], macro, p["lookback_years"], p["use_rate_adjustment"]
        )
        for k in active_keys
    }
    for k, s in pct_cache.items():
        valid = s.dropna()
        if len(valid):
            print(
                f"    {ETF_UNIVERSE[k]['name']} PE分位: "
                f"min={valid.min():.1f}% max={valid.max():.1f}% "
                f"<=30%天数={int((valid<=30).sum())}"
            )

    rows = []
    for dt in master_idx:
        liq_row = macro.asof(dt)
        liq = liquidity_score_row(
            float(liq_row["m1m2_gap"]), float(liq_row["turnover"])
        )
        liq_fac = liquidity_adjustment(liq)
        weights = {}
        for key in active_keys:
            pe_pct = float(pct_cache[key].asof(dt)) if pd.notna(pct_cache[key].asof(dt)) else 50.0
            base = position_from_pe_percentile(pe_pct, p)
            if base <= 0:
                weights[key] = 0.0
                continue
            q = float(quality_map[key].asof(dt)) if pd.notna(quality_map[key].asof(dt)) else 50.0
            if q < p["quality_min_score"]:
                weights[key] = 0.0
                continue
            w = base * quality_adjustment(q) * liq_fac
            weights[key] = min(ETF_UNIVERSE[key]["max_weight"], max(0.0, w))
        total = sum(weights.values())
        if total > 1.0:
            for k in weights:
                weights[k] /= total
        row = {f"w_{k}": weights.get(k, 0.0) for k in active_keys}
        rows.append(row)

    targets = pd.DataFrame(rows, index=master_idx)
    targets.to_csv(TARGETS_CACHE)
    print(f"  [已缓存] {TARGETS_CACHE}")
    return targets


def calc_target_weight(
    key: str,
    as_of: pd.Timestamp,
    pe_series: pd.Series,
    quality_series: pd.Series,
    macro: pd.DataFrame,
    p: dict,
) -> Tuple[float, dict]:
    pe_pct, adj_pe = build_adjusted_pe_percentile(
        pe_series, macro, as_of, p["lookback_years"], p["use_rate_adjustment"]
    )
    base = position_from_pe_percentile(pe_pct, p)
    if base <= 0:
        return 0.0, {"pe_pct": pe_pct, "adj_pe": adj_pe, "action": "SELL"}

    q = float(quality_series.asof(as_of)) if pd.notna(quality_series.asof(as_of)) else 50.0
    if q < p["quality_min_score"]:
        return 0.0, {"pe_pct": pe_pct, "quality": q, "action": "REJECT_QUALITY"}

    row = macro.loc[:as_of].iloc[-1] if len(macro.loc[:as_of]) else macro.iloc[-1]
    liq = liquidity_score_row(float(row["m1m2_gap"]), float(row["turnover"]))
    final = base * quality_adjustment(q) * liquidity_adjustment(liq)
    final = min(ETF_UNIVERSE[key]["max_weight"], max(0.0, final))
    return final, {
        "pe_pct": pe_pct,
        "adj_pe": adj_pe,
        "quality": q,
        "liquidity": liq,
        "base": base,
        "final": final,
        "action": "BUY",
    }


# =============================================================================
# Backtrader 多标的策略
# =============================================================================
class PandasDataETF(bt.feeds.PandasData):
    lines = ("pe",)
    params = (("pe", -1),)


class TriFactorMultiETFStrategy(bt.Strategy):
    params = (
        ("etf_keys", None),
        ("daily_targets", None),
        ("printlog", True),
        ("trades_only", False),
        ("bond_idle", False),
        ("bond_annual_rate", 0.025),
        ("rebalance_threshold", 0.03),
    )

    def __init__(self):
        self.etf_keys: List[str] = list(self.p.etf_keys or STRATEGY_RUNTIME.get("etf_keys", []))
        dt = self.p.daily_targets
        if dt is None or not isinstance(dt, pd.DataFrame):
            dt = STRATEGY_RUNTIME.get("daily_targets")
        self.daily_targets: pd.DataFrame = dt if isinstance(dt, pd.DataFrame) else pd.DataFrame()
        self.trade_records: List[dict] = []
        self._rebalance_count = 0

    def log(self, txt: str, dt=None):
        if self.p.printlog:
            dt = dt or self.datas[0].datetime.date(0)
            print(f"【{dt}】{txt}")

    def _accrue_bond(self):
        if not self.p.bond_idle:
            return
        if any(self.getposition(d).size > 0 for d in self.datas):
            return
        cash = self.broker.getcash()
        if cash > 0:
            self.broker.add_cash(cash * float(self.p.bond_annual_rate) / TRADING_DAYS_PER_YEAR)

    def _signal_date(self) -> pd.Timestamp:
        if len(self) > 1:
            return pd.Timestamp(self.datas[0].datetime.date(-1))
        return pd.Timestamp(self.datas[0].datetime.date(0))

    def _targets_for_today(self) -> Dict[str, float]:
        as_of = self._signal_date()
        if self.daily_targets is None or self.daily_targets.empty:
            return {k: 0.0 for k in self.etf_keys}
        row = self.daily_targets.asof(as_of)
        if row is None or (isinstance(row, pd.Series) and row.isna().all()):
            return {k: 0.0 for k in self.etf_keys}
        return {
            key: float(row.get(f"w_{key}", 0.0)) if pd.notna(row.get(f"w_{key}", 0.0)) else 0.0
            for key in self.etf_keys
        }

    def next(self):
        self._accrue_bond()
        targets = self._targets_for_today()
        port_value = self.broker.getvalue()
        if port_value <= 0 or np.isnan(port_value):
            return

        will_trade = False
        for i, d in enumerate(self.datas):
            key = self.etf_keys[i]
            tgt = targets.get(key, 0.0)
            price = float(d.close[0])
            if price <= 0 or np.isnan(price):
                continue
            cur_pct = self.getposition(d).size * price / port_value
            if abs(tgt - cur_pct) > self.p.rebalance_threshold:
                will_trade = True

        if will_trade:
            self._rebalance_count += 1
            if self.p.printlog and (not self.p.trades_only or will_trade):
                parts = [f"[{REBALANCE_TIME}]"]
                for key in self.etf_keys:
                    parts.append(f"{ETF_UNIVERSE[key]['name']}目标{targets[key]*100:.0f}%")
                parts.append(f"总资产={port_value:,.0f}")
                self.log(" | ".join(parts))

            for i, d in enumerate(self.datas):
                key = self.etf_keys[i]
                price = float(d.open[0])
                if price <= 0 or np.isnan(price):
                    continue
                tgt_val = port_value * targets.get(key, 0.0)
                if targets.get(key, 0.0) > 0 and tgt_val > 0:
                    comm = self.broker.getcommissioninfo(d)
                    est = max(tgt_val * comm.p.commission, 5.0)
                    tgt_val = max(0.0, tgt_val - est - 1.0)
                self.order_target_value(target=tgt_val, data=d)

    def notify_order(self, order):
        if order.status in (order.Submitted, order.Accepted):
            return
        if order.status == order.Completed:
            key = order.data._name
            side = "买入" if order.isbuy() else "卖出"
            if self.p.printlog:
                self.log(
                    f"{ETF_UNIVERSE.get(key, {}).get('name', key)} 成交{side} "
                    f"价={order.executed.price:.3f} 量={abs(order.executed.size):.0f} "
                    f"持仓={int(self.getposition(order.data).size)}"
                )
            if self.p.trades_only:
                self.trade_records.append(
                    {
                        "date": self.datas[0].datetime.date(0),
                        "etf": key,
                        "side": side,
                        "price": float(order.executed.price),
                        "size": int(abs(order.executed.size)),
                    }
                )
        elif order.status in (order.Margin, order.Rejected, order.Canceled):
            key = order.data._name
            if self.p.printlog:
                self.log(
                    f"{ETF_UNIVERSE.get(key, {}).get('name', key)} 未成交 "
                    f"[{bt.Order.Status[order.status]}]"
                )


def print_targets_diagnostics(targets: pd.DataFrame, active_keys: List[str]) -> None:
    wcols = [f"w_{k}" for k in active_keys]
    total = targets[wcols].sum(axis=1)
    invest_days = int((total > 0.01).sum())
    print(
        f"\n信号诊断: 有仓位日 {invest_days}/{len(targets)} "
        f"({invest_days / len(targets) * 100:.1f}%) | "
        f"最大合计仓位 {total.max()*100:.1f}% | 均值的仓位日 {total[total>0.01].mean()*100:.1f}%"
    )
    if invest_days == 0:
        print("  [警告] 全程无买入信号：请 --refresh 重建，或检查 PE/质量/流动性参数")


def prepare_feeds(
    start: str,
    end: str,
    use_cache: bool = True,
    fast_quality: bool = False,
) -> Tuple[
    Dict[str, pd.DataFrame],
    Dict[str, pd.Series],
    Dict[str, pd.Series],
    pd.DataFrame,
    pd.DataFrame,
    List[str],
]:
    pe_map, q_map, price_map = {}, {}, {}
    end_s = end or datetime.today().strftime("%Y-%m-%d")
    pe_start = (pd.Timestamp(start) - pd.DateOffset(years=TFQS_PARAMS["lookback_years"] + 1)).strftime("%Y-%m-%d")

    active_keys: List[str] = []
    with BaostockSession():
        macro = build_macro_daily(pe_start, end_s, use_cache=use_cache)
        for key, cfg in ETF_UNIVERSE.items():
            print(f"\n[{cfg['name']}]")
            try:
                pe = build_index_median_pe(key, pe_start, end_s, use_cache=use_cache)
            except RuntimeError as e:
                print(f"  [跳过] {cfg['name']}: {e}")
                continue
            q = build_quality_daily(
                key, pe, pe_start, end_s, use_cache=use_cache, fast=fast_quality
            )
            px = fetch_kline_daily(cfg["index"], pe_start, end_s)
            if px.empty:
                print(f"  [跳过] {cfg['name']}: 无行情")
                continue
            px.index = pd.to_datetime(px.index)
            px = scale_index_prices_to_etf_like(px, cfg["price_scale"])
            px["pe"] = pe.reindex(px.index, method="ffill")
            px = px.dropna(subset=["close", "pe"])
            pe_map[key] = pe
            q_map[key] = q
            price_map[key] = px
            active_keys.append(key)

    if "hs300" not in price_map:
        raise RuntimeError("沪深300 数据不可用，无法回测")

    master_idx = pd.to_datetime(price_map["hs300"].index)
    master_idx = master_idx[
        (master_idx >= pd.Timestamp(start)) & (master_idx <= pd.Timestamp(end_s))
    ]
    macro = macro.reindex(master_idx, method="ffill").ffill()
    for key in active_keys:
        q_map[key] = q_map[key].reindex(master_idx, method="ffill").fillna(50.0)

    daily_targets = precompute_daily_targets(
        master_idx, pe_map, q_map, macro, active_keys, TFQS_PARAMS, use_cache=use_cache
    )
    print_targets_diagnostics(daily_targets, active_keys)

    feeds = {}
    for key in active_keys:
        df = price_map[key].copy()
        df.index = pd.to_datetime(df.index)
        df = df.reindex(master_idx, method="ffill").bfill()
        df = df.dropna(subset=["open", "close"])
        df["openinterest"] = 0.0
        feeds[key] = df.rename(columns=str.lower)

    if feeds["hs300"].empty:
        raise RuntimeError("对齐后无有效交易日，请检查 start/end 或数据下载")

    STRATEGY_RUNTIME["etf_keys"] = active_keys
    STRATEGY_RUNTIME["daily_targets"] = daily_targets

    return feeds, pe_map, q_map, macro, daily_targets, active_keys


def run_tfqs_backtest(
    feeds: Dict[str, pd.DataFrame],
    daily_targets: pd.DataFrame,
    active_keys: List[str],
    plot: bool = False,
    trades_only: bool = False,
    bond_idle: bool = False,
    bond_rate: float = 0.025,
    quiet: bool = False,
) -> dict:
    cerebro = bt.Cerebro()
    for key in active_keys:
        cerebro.adddata(PandasDataETF(dataname=feeds[key]), name=key)

    STRATEGY_RUNTIME["etf_keys"] = active_keys
    STRATEGY_RUNTIME["daily_targets"] = daily_targets

    cerebro.addstrategy(
        TriFactorMultiETFStrategy,
        etf_keys=active_keys,
        daily_targets=daily_targets,
        printlog=not quiet,
        trades_only=trades_only,
        bond_idle=bond_idle,
        bond_annual_rate=bond_rate,
    )
    cerebro.broker.setcash(INITIAL_CASH)
    cerebro.broker.addcommissioninfo(AShareCommission())
    cerebro.broker.set_coo(True)
    cerebro.broker.set_checksubmit(False)

    if not quiet:
        idx = feeds["hs300"].index
        print(f"\n回测区间: {idx[0].date()} ~ {idx[-1].date()}")
        print(f"标的: {', '.join(c['name'] for c in ETF_UNIVERSE.values())}")
        print("因子: 利率调整PE + 质量(ROE/PEG) + 流动性(M1-M2/成交额)")

    results = cerebro.run()
    strat = results[0]
    final = cerebro.broker.getvalue()
    bt_start, bt_end = feeds["hs300"].index[0], feeds["hs300"].index[-1]

    return {
        "final": final,
        "start": bt_start,
        "end": bt_end,
        "strat": strat,
        "bond_idle": bond_idle,
        "rebalances": getattr(strat, "_rebalance_count", 0),
    }


def main():
    parser = argparse.ArgumentParser(description="三因子宽基ETF策略 TFQS")
    parser.add_argument("--start", default=BACKTEST_START)
    parser.add_argument("--end", default=BACKTEST_END)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--trades-only", action="store_true")
    parser.add_argument("--refresh", action="store_true", help="忽略缓存重新下载")
    parser.add_argument("--max-stocks", type=int, default=0)
    parser.add_argument("--skip-bond-compare", action="store_true")
    parser.add_argument("--bond-rate", type=float, default=0.025)
    parser.add_argument(
        "--full-quality",
        action="store_true",
        help="质量因子用杜邦抽样（较慢）；默认用指数典型 ROE/PEG",
    )
    args = parser.parse_args()

    global MAX_CONSTITUENTS
    if args.max_stocks > 0:
        MAX_CONSTITUENTS = args.max_stocks

    end_s = args.end or datetime.today().strftime("%Y-%m-%d")
    print("准备数据（首次较慢）...")
    if args.refresh:
        import glob

        for f in [TARGETS_CACHE, MACRO_CACHE] + glob.glob(
            os.path.join(CACHE_DIR, "tfqs_quality_*.csv")
        ):
            if os.path.isfile(f):
                os.remove(f)

    feeds, pe_map, q_map, macro, daily_targets, active_keys = prepare_feeds(
        args.start,
        end_s,
        use_cache=not args.refresh,
        fast_quality=not args.full_quality,
    )

    r1 = run_tfqs_backtest(
        feeds,
        daily_targets,
        active_keys,
        plot=args.plot,
        trades_only=args.trades_only,
        bond_idle=False,
    )
    cum = (r1["final"] / INITIAL_CASH - 1) * 100
    ann = calc_annualized_return(INITIAL_CASH, r1["final"], r1["start"], r1["end"]) * 100
    print("\n========== TFQS 回测结果 ==========")
    print(f"  期末资产: {r1['final']:,.2f}")
    print(f"  累计收益: {cum:.2f}%")
    print(f"  年化收益: {ann:.2f}%")
    print(f"  调仓次数: {r1.get('rebalances', 0)}")

    if args.trades_only and r1["strat"].trade_records:
        print("\n--- 成交明细 ---")
        for t in r1["strat"].trade_records:
            print(f"  {t['date']} {ETF_UNIVERSE[t['etf']]['name']} {t['side']} {t['size']}股 @ {t['price']:.3f}")

    if not args.skip_bond_compare:
        r2 = run_tfqs_backtest(
            feeds,
            daily_targets,
            active_keys,
            bond_idle=True,
            bond_rate=args.bond_rate,
            quiet=True,
        )
        cum2 = (r2["final"] / INITIAL_CASH - 1) * 100
        ann2 = calc_annualized_return(INITIAL_CASH, r2["final"], r2["start"], r2["end"]) * 100
        print("\n--- 空仓配置国债对比 ---")
        print(f"  累计收益: {cum2:.2f}% | 年化: {ann2:.2f}%")
        print(f"  较现金空仓多: {r2['final'] - r1['final']:,.0f} 元")


if __name__ == "__main__":
    main()
