# -*- coding: utf-8 -*-
"""
改良双低轮动（债性保护 + 弹性进攻）— AKShare + Baostock + Pandas 回测

【策略逻辑概要】
  1. 筛选池：剩余规模(发行规模 proxy)≥1亿、正股非ST、剔除已公告强赎
  2. 债底保护：纯债溢价率 < 20%
  3. 多因子打分（截面排名合成）：
       - 转债价格（越低越好）
       - 转股溢价率（越低越好）
       - 正股20日波动率（越高越好，期权时间价值）
       - 正股约1个月动量「适中」（0~15% 区间得分最高）
       - 经典双低 = 价格 + 溢价率×100（辅助）
  4. 周度调仓：每周五收盘信号 → 下周一开盘换仓（日线近似）
  5. 持仓 20~30 只（默认25），等权，单券权重上限 5%

【数据来源】
  - 转债价/溢价/纯债溢价：akshare bond_zh_cov_value_analysis（按券缓存）
  - 转债静态信息/规模：akshare bond_zh_cov、bond_cov_comparison
  - 强赎名单：akshare bond_cb_redeem_jsl
  - 正股行情：baostock 日线（前复权）

【运行】
  pip install -r requirements_cb_dual_low.txt
  python cb_dual_low_rotation.py
  python cb_dual_low_rotation.py --max-bonds 60   # 快速试跑
  python cb_dual_low_rotation.py --refresh
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple

import akshare as ak
import baostock as bs
import numpy as np
import pandas as pd

# =============================================================================
# 参数
# =============================================================================
BACKTEST_START = "2018-01-01"
BACKTEST_END = "2025-12-31"
INITIAL_CASH = 1_000_000.0
COMMISSION_RATE = 0.0003
MIN_COMMISSION = 5.0
TRADING_DAYS_PER_YEAR = 252

HOLD_COUNT = 25
HOLD_MIN, HOLD_MAX = 20, 30
MAX_WEIGHT = 0.05
MIN_ISSUE_SIZE_YI = 1.0  # 亿元
MAX_PURE_BOND_PREMIUM = 20.0  # %

MOMENTUM_LOW = 0.0
MOMENTUM_HIGH = 0.15
VOL_WINDOW = 20
MOM_WINDOW = 21

FACTOR_WEIGHTS = {
    "price": 0.25,
    "premium": 0.25,
    "vol": 0.20,
    "momentum": 0.20,
    "dual_low": 0.10,
}

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "cb_dual_low")
BOND_VALUE_DIR = os.path.join(CACHE_DIR, "bond_value")
STOCK_PRICE_DIR = os.path.join(CACHE_DIR, "stock_price")
META_CACHE = os.path.join(CACHE_DIR, "universe_meta.csv")
PANEL_CACHE = os.path.join(CACHE_DIR, "bond_panel.pkl")
NAV_CACHE = os.path.join(CACHE_DIR, "nav_series.csv")
YEARLY_CACHE = os.path.join(CACHE_DIR, "yearly_returns.csv")


# =============================================================================
# 工具
# =============================================================================
def _ensure_dirs() -> None:
    os.makedirs(BOND_VALUE_DIR, exist_ok=True)
    os.makedirs(STOCK_PRICE_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)


def _retry_call(func, retries: int = 4, sleep_sec: float = 2.0):
    last_err = None
    for i in range(retries):
        try:
            return func()
        except Exception as e:
            last_err = e
            time.sleep(sleep_sec * (i + 1))
    raise last_err


def _norm_code(raw: str) -> str:
    s = str(raw).strip()
    if "." in s:
        s = s.split(".")[-1]
    return s.zfill(6)[-6:]


def _stock_bs_code(code6: str) -> str:
    c = _norm_code(code6)
    return f"sh.{c}" if c.startswith(("5", "6", "9")) else f"sz.{c}"


def _bond_file(code: str) -> str:
    return os.path.join(BOND_VALUE_DIR, f"{_norm_code(code)}.csv")


def _stock_file(code: str) -> str:
    return os.path.join(STOCK_PRICE_DIR, f"{_norm_code(code)}.csv")


def calc_annualized_return(initial: float, final: float, start: pd.Timestamp, end: pd.Timestamp) -> float:
    if initial <= 0 or final <= 0:
        return 0.0
    days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    return (final / initial) ** (365.25 / days) - 1.0


def is_forced_redeem_status(status: object) -> bool:
    if status is None or (isinstance(status, float) and np.isnan(status)):
        return False
    s = str(status).strip()
    if not s:
        return False
    if "不强赎" in s or "无需" in s or "公告不强赎" in s:
        return False
    if "公告" in s and "强赎" in s:
        return True
    if s in ("已公告强赎", "公告要强赎"):
        return True
    if "强赎" in s and "天" not in s and len(s) <= 8:
        return True
    return False


def is_st_name(name: object) -> bool:
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return False
    s = str(name).upper()
    return "ST" in s


def rank_score(series: pd.Series, ascending: bool = True) -> pd.Series:
    """截面分位得分 0~1，ascending=True 表示原值越小得分越高。"""
    if series.empty:
        return series
    r = series.rank(method="average", ascending=ascending)
    return (r - 1) / max(len(r) - 1, 1)


def momentum_sweet_score(ret: pd.Series) -> pd.Series:
    """1个月涨跌幅适中：落在 [0, 15%] 得分最高，两端递减。"""
    x = ret.fillna(0.0)
    mid = (MOMENTUM_LOW + MOMENTUM_HIGH) / 2
    half = (MOMENTUM_HIGH - MOMENTUM_LOW) / 2 + 1e-6
    dist = (x - mid).abs()
    raw = 1.0 - (dist / (half * 2)).clip(0, 1)
    return raw


# =============================================================================
# 数据下载
# =============================================================================
def fetch_universe_meta(refresh: bool = False) -> pd.DataFrame:
    """
    合并转债比价表 + 发行规模 + 强赎状态，得到静态映射表。
    """
    _ensure_dirs()
    if os.path.isfile(META_CACHE) and not refresh:
        return pd.read_csv(META_CACHE, dtype={"bond_code": str, "stock_code": str})

    cov = _retry_call(ak.bond_zh_cov)
    redeem = _retry_call(ak.bond_cb_redeem_jsl)

    cov = cov.rename(
        columns={
            "债券代码": "bond_code",
            "债券简称": "bond_name",
            "正股代码": "stock_code",
            "正股简称": "stock_name",
            "发行规模": "issue_size",
            "上市时间": "list_date",
        }
    )
    redeem = redeem.rename(columns={"代码": "bond_code", "强赎状态": "redeem_status"})

    cov["bond_code"] = cov["bond_code"].map(_norm_code)
    redeem["bond_code"] = redeem["bond_code"].map(_norm_code)
    cov["stock_code"] = cov["stock_code"].map(_norm_code)

    meta = cov[
        ["bond_code", "bond_name", "stock_code", "stock_name", "issue_size", "list_date"]
    ].copy()
    try:
        comp = _retry_call(ak.bond_cov_comparison)
        comp = comp.rename(
            columns={
                "转债代码": "bond_code",
                "转债名称": "bond_name_cmp",
                "正股代码": "stock_code_cmp",
                "正股名称": "stock_name_cmp",
                "强赎触发价": "redeem_trigger",
            }
        )
        comp["bond_code"] = comp["bond_code"].map(_norm_code)
        meta = meta.merge(
            comp[["bond_code", "redeem_trigger", "stock_name_cmp"]],
            on="bond_code",
            how="left",
        )
        meta["stock_name"] = meta["stock_name"].fillna(meta.get("stock_name_cmp"))
    except Exception:
        meta["redeem_trigger"] = np.nan
    meta = meta.merge(
        redeem[["bond_code", "redeem_status"]],
        on="bond_code",
        how="left",
    )
    meta["issue_size"] = pd.to_numeric(meta["issue_size"], errors="coerce")
    meta["list_date"] = pd.to_datetime(meta["list_date"], errors="coerce")
    meta["forced_redeem"] = meta["redeem_status"].map(is_forced_redeem_status)
    meta["is_st"] = meta["stock_name"].map(is_st_name)
    meta.to_csv(META_CACHE, index=False, encoding="utf-8-sig")
    return meta


def _download_one_bond_value(code: str, start: str, end: str) -> Tuple[str, bool]:
    path = _bond_file(code)
    if os.path.isfile(path):
        return code, True
    try:
        df = _retry_call(lambda: ak.bond_zh_cov_value_analysis(symbol=code))
        if df is None or df.empty:
            return code, False
        df = df.rename(
            columns={
                "日期": "date",
                "收盘价": "close",
                "纯债价值": "pure_bond_value",
                "转股价值": "conv_value",
                "纯债溢价率": "pure_premium",
                "转股溢价率": "conv_premium",
            }
        )
        df["date"] = pd.to_datetime(df["date"])
        df["bond_code"] = _norm_code(code)
        for c in ("close", "pure_premium", "conv_premium", "conv_value", "pure_bond_value"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.sort_values("date")
        df.to_csv(path, index=False, encoding="utf-8-sig")
        time.sleep(0.15)
        return code, True
    except Exception:
        return code, False


def build_bond_panel(
    meta: pd.DataFrame,
    start: str,
    end: str,
    max_bonds: Optional[int] = None,
    refresh: bool = False,
    workers: int = 4,
) -> pd.DataFrame:
    _ensure_dirs()
    if os.path.isfile(PANEL_CACHE) and not refresh:
        panel = pd.read_pickle(PANEL_CACHE)
        panel["date"] = pd.to_datetime(panel["date"])
        return panel

    m = meta.copy()
    m["bond_code"] = m["bond_code"].map(_norm_code)
    m["list_date"] = pd.to_datetime(m["list_date"], errors="coerce")
    m = m[m["issue_size"].fillna(0) >= MIN_ISSUE_SIZE_YI]
    m = m[~m["forced_redeem"].fillna(False)]
    m = m[~m["is_st"].fillna(False)]
    m = m[m["list_date"].isna() | (m["list_date"] <= pd.Timestamp(end))]
    ld = m["list_date"]
    m["dl_priority"] = np.select(
        [
            ld.isna(),
            (ld >= pd.Timestamp(start)) & (ld <= pd.Timestamp("2022-12-31")),
            ld < pd.Timestamp(start),
        ],
        [1, 0, 2],
        default=3,
    )
    m = m.sort_values(["dl_priority", "list_date"], ascending=[True, True])
    codes = m["bond_code"].dropna().unique().tolist()
    codes = [c for c in codes if c and str(c) != "nan"]
    if max_bonds:
        codes = codes[:max_bonds]

    if refresh:
        for c in codes:
            p = _bond_file(c)
            if os.path.isfile(p):
                os.remove(p)

    todo = [c for c in codes if not os.path.isfile(_bond_file(c))]
    print(f"下载转债价值分析: 待拉取 {len(todo)} / 共 {len(codes)} 只（已有缓存则跳过）")
    ok = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_download_one_bond_value, c, start, end): c for c in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            code, success = fut.result()
            ok += int(success)
            if i % 20 == 0 or i == len(todo):
                print(f"  进度 {i}/{len(todo)} 成功累计 {ok}")

    frames: List[pd.DataFrame] = []
    for c in codes:
        path = _bond_file(c)
        if not os.path.isfile(path):
            continue
        df = pd.read_csv(path, parse_dates=["date"])
        if df.empty:
            continue
        m = meta[meta["bond_code"] == c]
        if not m.empty:
            row = m.iloc[0]
            df["stock_code"] = row.get("stock_code", np.nan)
            df["issue_size"] = row.get("issue_size", np.nan)
            df["forced_redeem"] = bool(row.get("forced_redeem", False))
            df["is_st"] = bool(row.get("is_st", False))
            df["list_date"] = row.get("list_date", pd.NaT)
        frames.append(df)

    if not frames:
        raise RuntimeError("未获取到任何转债日线，请检查网络或 --max-bonds")

    panel = pd.concat(frames, ignore_index=True)
    panel = panel[(panel["date"] >= pd.Timestamp(start)) & (panel["date"] <= pd.Timestamp(end))]
    panel["bond_code"] = panel["bond_code"].map(_norm_code)
    panel = panel.sort_values(["bond_code", "date"])
    panel.to_pickle(PANEL_CACHE)
    print(f"转债面板: {panel['bond_code'].nunique()} 只, {len(panel)} 行")
    return panel


def _download_stock_baostock(code6: str, start: str, end: str) -> bool:
    path = _stock_file(code6)
    if os.path.isfile(path):
        return True
    bs_code = _stock_bs_code(code6)
    lg = bs.login()
    if lg.error_code != "0":
        return False
    try:
        rs = bs.query_history_k_data_plus(
            bs_code,
            "date,open,high,low,close,volume",
            start_date=start,
            end_date=end,
            frequency="d",
            adjustflag="2",
        )
        if rs is None:
            return False
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        if rs.error_code != "0" or not rows:
            return False
        df = pd.DataFrame(rows, columns=rs.fields)
        df["date"] = pd.to_datetime(df["date"])
        for c in ("open", "high", "low", "close", "volume"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["stock_code"] = _norm_code(code6)
        df.to_csv(path, index=False, encoding="utf-8-sig")
        return True
    finally:
        bs.logout()


def _download_stocks_batch(codes: List[str], start: str, end: str) -> None:
    """单会话批量拉取正股，减少 login/logout 失败。"""
    need = [c for c in codes if not os.path.isfile(_stock_file(c))]
    if not need:
        return
    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"Baostock 登录失败: {lg.error_msg}")
    try:
        for i, code6 in enumerate(need, 1):
            path = _stock_file(code6)
            if os.path.isfile(path):
                continue
            bs_code = _stock_bs_code(code6)
            rs = bs.query_history_k_data_plus(
                bs_code,
                "date,open,high,low,close,volume",
                start_date=start,
                end_date=end,
                frequency="d",
                adjustflag="2",
            )
            if rs is None or rs.error_code != "0":
                continue
            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
            if not rows:
                continue
            df = pd.DataFrame(rows, columns=rs.fields)
            df["date"] = pd.to_datetime(df["date"])
            for c in ("open", "high", "low", "close", "volume"):
                df[c] = pd.to_numeric(df[c], errors="coerce")
            df["stock_code"] = _norm_code(code6)
            df.to_csv(path, index=False, encoding="utf-8-sig")
            if i % 30 == 0:
                print(f"  正股行情 {i}/{len(need)}")
    finally:
        bs.logout()


def build_stock_features(
    stock_codes: List[str],
    start: str,
    end: str,
    refresh: bool = False,
) -> pd.DataFrame:
    _ensure_dirs()
    start_pad = (pd.Timestamp(start) - pd.DateOffset(days=90)).strftime("%Y-%m-%d")
    codes = sorted({_norm_code(c) for c in stock_codes if c and str(c) != "nan"})
    if refresh:
        for c in codes:
            p = _stock_file(c)
            if os.path.isfile(p):
                os.remove(p)

    _download_stocks_batch(codes, start_pad, end)

    frames = []
    for c in codes:
        p = _stock_file(c)
        if not os.path.isfile(p):
            continue
        df = pd.read_csv(p, parse_dates=["date"])
        if df.empty:
            continue
        df = df.sort_values("date")
        df["ret"] = df["close"].pct_change()
        df["vol20"] = df["ret"].rolling(VOL_WINDOW).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
        df["mom21"] = df["close"].pct_change(MOM_WINDOW)
        frames.append(df[["date", "stock_code", "close", "vol20", "mom21"]])

    if not frames:
        raise RuntimeError("正股行情为空，请检查 Baostock 连接")
    out = pd.concat(frames, ignore_index=True)
    return out


# =============================================================================
# 信号与回测
# =============================================================================
def filter_universe(df: pd.DataFrame) -> pd.DataFrame:
    """单日截面可交易池。"""
    m = df.copy()
    m = m[m["close"].notna() & (m["close"] > 0)]
    m = m[m["pure_premium"].notna() & (m["pure_premium"] < MAX_PURE_BOND_PREMIUM)]
    m = m[m["conv_premium"].notna()]
    if "issue_size" in m.columns:
        m = m[m["issue_size"].fillna(0) >= MIN_ISSUE_SIZE_YI]
    if "is_st" in m.columns:
        m = m[~m["is_st"].fillna(False)]
    if "forced_redeem" in m.columns:
        m = m[~m["forced_redeem"].fillna(False)]
    if "list_date" in m.columns:
        m = m[m["list_date"].isna() | (m["date"] >= m["list_date"])]
    return m


def score_cross_section(df: pd.DataFrame) -> pd.DataFrame:
    """多因子合成得分（越大越好）。"""
    x = df.copy()
    x["dual_low"] = x["close"] + x["conv_premium"] * 100.0
    x["score"] = (
        rank_score(x["close"], ascending=True) * FACTOR_WEIGHTS["price"]
        + rank_score(x["conv_premium"], ascending=True) * FACTOR_WEIGHTS["premium"]
        + rank_score(x["vol20"], ascending=False) * FACTOR_WEIGHTS["vol"]
        + momentum_sweet_score(x["mom21"]) * FACTOR_WEIGHTS["momentum"]
        + rank_score(x["dual_low"], ascending=True) * FACTOR_WEIGHTS["dual_low"]
    )
    return x.sort_values("score", ascending=False)


def weekly_rebalance_dates(trade_days: pd.DatetimeIndex) -> List[pd.Timestamp]:
    s = pd.Series(trade_days, index=trade_days)
    fridays = s[s.index.dayofweek == 4]
    return fridays.tolist()


def assign_equal_weights(codes: List[str], n_target: int = HOLD_COUNT) -> Dict[str, float]:
    n = min(n_target, len(codes))
    if n <= 0:
        return {}
    selected = codes[:n]
    w = min(1.0 / len(selected), MAX_WEIGHT)
    return {c: w for c in selected}


def run_backtest(
    panel: pd.DataFrame,
    stock_feat: pd.DataFrame,
    start: str = BACKTEST_START,
    end: str = BACKTEST_END,
    hold_count: int = HOLD_COUNT,
) -> Tuple[pd.Series, pd.DataFrame]:
    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    panel["bond_code"] = panel["bond_code"].map(_norm_code)
    panel["stock_code"] = panel["stock_code"].map(_norm_code)
    stock_feat = stock_feat.copy()
    stock_feat["date"] = pd.to_datetime(stock_feat["date"])
    stock_feat["stock_code"] = stock_feat["stock_code"].map(_norm_code)

    stock_feat = stock_feat.rename(columns={"close": "stock_close"})
    merged = panel.merge(
        stock_feat,
        on=["date", "stock_code"],
        how="left",
    )
    merged = merged[(merged["date"] >= start) & (merged["date"] <= end)]

    trade_days = pd.DatetimeIndex(sorted(merged["date"].unique()))
    rebal_days = weekly_rebalance_dates(trade_days)

    # 执行日：信号周五 → 下周一开盘（用 open 收益；无 open 则用 close）
    day_panel = merged.set_index(["date", "bond_code"]).sort_index()
    close_wide = merged.pivot_table(index="date", columns="bond_code", values="close")
    close_wide = close_wide.reindex(trade_days).sort_index()
    daily_ret = close_wide.pct_change()

    cash = INITIAL_CASH
    holdings: Dict[str, float] = {}  # code -> 市值权重近似：股数*价 用权重跟踪
    weights: Dict[str, float] = {}
    nav_records = []
    rebalance_log = []

    def next_trade_day(signal_day: pd.Timestamp) -> Optional[pd.Timestamp]:
        idx = trade_days.get_indexer([signal_day], method="pad")[0]
        if idx < 0 or idx + 1 >= len(trade_days):
            return None
        return trade_days[idx + 1]

    exec_map: Dict[pd.Timestamp, pd.Timestamp] = {}
    for fri in rebal_days:
        idx = trade_days.get_indexer([fri], method="pad")[0]
        if idx >= 0 and idx + 1 < len(trade_days):
            exec_map[trade_days[idx + 1]] = pd.Timestamp(fri)

    for i, dt in enumerate(trade_days):
        if dt in exec_map:
            signal_day = exec_map[dt]
            snap = merged[merged["date"] == signal_day]
            pool = filter_universe(snap)
            if len(pool) >= HOLD_MIN:
                scored = score_cross_section(pool)
                top_codes = scored.head(hold_count)["bond_code"].tolist()
                new_w = assign_equal_weights(top_codes, hold_count)
                old_set, new_set = set(weights), set(new_w)
                turnover = len(old_set ^ new_set) / max(len(old_set | new_set) or 1, 1)
                cost = cash * turnover * COMMISSION_RATE * 2
                if turnover > 0:
                    cost = max(cost, MIN_COMMISSION)
                cash -= cost
                weights = new_w
                rebalance_log.append(
                    {
                        "signal_date": signal_day,
                        "exec_date": dt,
                        "n": len(weights),
                        "cost": cost,
                        "codes": ",".join(top_codes[:5]) + "...",
                    }
                )

        port_ret = 0.0
        if weights:
            r = daily_ret.loc[dt]
            for code, w in weights.items():
                if code in r.index and pd.notna(r[code]):
                    port_ret += w * r[code]
        cash *= 1.0 + port_ret
        nav_records.append({"date": dt, "nav": cash})

    nav = pd.Series(
        {pd.Timestamp(r["date"]): r["nav"] for r in nav_records},
        name="nav",
    ).sort_index()
    log_df = pd.DataFrame(rebalance_log)
    return nav, log_df


def yearly_annualized_table(nav: pd.Series) -> pd.DataFrame:
    rows = []
    for year in range(2018, 2026):
        sub = nav[(nav.index.year == year)]
        if len(sub) < 2:
            rows.append({"年份": year, "区间收益": np.nan, "年化收益": np.nan, "交易日": 0})
            continue
        start_v, end_v = sub.iloc[0], sub.iloc[-1]
        total_ret = end_v / start_v - 1.0
        n = len(sub)
        ann = (1.0 + total_ret) ** (TRADING_DAYS_PER_YEAR / max(n, 1)) - 1.0
        rows.append(
            {
                "年份": year,
                "区间收益": total_ret,
                "年化收益": ann,
                "交易日": n,
            }
        )
    return pd.DataFrame(rows)


def print_strategy_explanation() -> None:
    print(
        """
================================================================================
【运转逻辑说明】
================================================================================
1) 筛选池（债性 + 风控）
   - 发行规模 ≥ 1 亿元（AKShare 静态「发行规模」近似剩余规模门槛）
   - 正股名称含 ST 剔除
   - 集思录强赎表标记「已公告强赎」等状态剔除
   - 纯债溢价率 < 20%：价格贴近债底，下行有缓冲

2) 多因子打分（每周五收盘截面）
   - 价格、转股溢价率：越低越好（经典双低思想）
   - 正股 20 日年化波动率：越高越好（期权 Gamma/Vega 弹性）
   - 正股 21 日涨跌幅：0~15% 得分最高（避免追高与深跌正股）
   - 经典双低 = 收盘价 + 溢价率×100 作辅助权重

3) 组合构建
   - 取得分前 25 只（可在 20~30 之间调整）
   - 等权，单券权重 cap 5%
   - 周五信号 → 下周一按收盘价收益近似换仓（日线回测）

4) 回测撮合
   - 组合日收益 = Σ 权重 × 个券日收益率
   - 调仓按换手估算双边佣金万三（最低 5 元）

5) 数据局限（请知悉）
   - 历史截面用「当前存续券 + 历史价值分析」拼接，存在生存者偏差
   - 剩余规模用发行规模代替；历史 ST/强赎为近似
================================================================================
"""
    )


# =============================================================================
# main
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="改良双低可转债周轮动回测")
    parser.add_argument("--start", default=BACKTEST_START)
    parser.add_argument("--end", default=BACKTEST_END)
    parser.add_argument("--hold", type=int, default=HOLD_COUNT, help="持仓只数 20-30")
    parser.add_argument("--max-bonds", type=int, default=0, help="仅下载前 N 只转债(调试)")
    parser.add_argument("--refresh", action="store_true", help="忽略面板缓存重新下载")
    parser.add_argument("--workers", type=int, default=3, help="转债下载并发")
    args = parser.parse_args()

    hold = int(np.clip(args.hold, HOLD_MIN, HOLD_MAX))
    max_bonds = args.max_bonds if args.max_bonds > 0 else None

    print_strategy_explanation()
    _ensure_dirs()

    print("1/4 拉取转债静态信息...")
    meta = fetch_universe_meta(refresh=args.refresh)
    print(f"     元数据 {len(meta)} 条")

    print("2/4 构建转债日频面板（首次较慢，写入 cache/cb_dual_low）...")
    panel = build_bond_panel(
        meta,
        args.start,
        args.end,
        max_bonds=max_bonds,
        refresh=args.refresh,
        workers=args.workers,
    )

    stock_codes = panel["stock_code"].dropna().unique().tolist()
    print(f"3/4 下载正股特征 {len(stock_codes)} 只 (Baostock)...")
    stock_feat = build_stock_features(
        stock_codes,
        args.start,
        args.end,
        refresh=args.refresh,
    )

    print("4/4 周度轮动回测...")
    nav, reb_log = run_backtest(panel, stock_feat, args.start, args.end, hold)
    nav.to_csv(NAV_CACHE, header=True, encoding="utf-8-sig")

    ytable = yearly_annualized_table(nav)
    total_ann = calc_annualized_return(
        nav.iloc[0], nav.iloc[-1], nav.index[0], nav.index[-1]
    )

    print("\n========== 回测区间 ==========")
    print(f"  {args.start} ~ {args.end}")
    print(f"  初始资金: {INITIAL_CASH:,.0f}")
    print(f"  期末净值: {nav.iloc[-1]:,.2f}")
    print(f"  全区间年化: {total_ann * 100:.2f}%")
    print(f"  调仓次数: {len(reb_log)}")

    print("\n========== 分年度年化收益率 ==========")
    for _, row in ytable.iterrows():
        y = int(row["年份"])
        if pd.isna(row["年化收益"]):
            print(f"  {y}: 无数据")
        else:
            print(
                f"  {y}: 年化 {row['年化收益'] * 100:>7.2f}%  "
                f"(当年区间收益 {row['区间收益'] * 100:>7.2f}%, {int(row['交易日'])} 交易日)"
            )

    ytable.to_csv(YEARLY_CACHE, index=False, encoding="utf-8-sig")
    print(f"\n分年度结果已写入: {YEARLY_CACHE}")
    print("说明: 年化按当年交易日数折算 (252/n)。完整逻辑见脚本顶部注释。")


if __name__ == "__main__":
    main()
