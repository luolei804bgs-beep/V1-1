# -*- coding: utf-8 -*-
"""
沪深300 PE 分位数轮动策略 — Baostock 数据 + Backtrader 回测

【策略逻辑】
  1. 用沪深300 成分股 peTTM 的中位数，近似指数滚动市盈率
  2. 在 LOOKBACK_YEARS 年历史里算当前 PE 的经验分位数
  3. 分位数 ≤ 20% → 满仓；≥ 80% → 清仓；中间持币
  4. 每个交易日早盘 9:35 调仓（日线回测：用昨收 PE + 当日开盘价撮合）

【数据说明】
  - Baostock 指数 sh.000300 的 peTTM 字段恒为 0，无法直接使用
  - Baostock 对 sh.510300 ETF 往往无日线，回测用 sh.000300 指数价格代替
    （与 510300 高度相关；实盘请交易 510300）
  - PE 首次运行会拉取约 300 只成分股 peTTM 并缓存到 cache/hs300_pe_median.csv

【PyCharm 运行】
  pip install baostock backtrader pandas numpy matplotlib
  python hs300_pe_backtrader.py          # 单因子 PE 版
  python tfqs_backtrader.py              # 三因子多 ETF 版（PE+利率+质量+流动性）
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from typing import List, Optional

import backtrader as bt
import baostock as bs
import numpy as np
import pandas as pd

# =============================================================================
# 一、策略参数（对应原脚本顶部的常量）
# =============================================================================
INDEX_CODE = "sh.000300"          # 回测交易标的：沪深300 指数（Baostock 代码格式）
ETF_CODE_REAL = "sh.510300"       # 实盘应对应的 ETF（仅作说明）
HS300_QUERY_DATE = "2024-01-02"   # 取成分股列表的参考日期
# 指数收盘约 3000~5000「点」，ETF 净值约 3~5「元」；回测下单前除以该比例，使资金利用率合理
INDEX_TO_ETF_PRICE_SCALE = 1000.0

PE_BUY_THRESHOLD = 20.0           # 分位数 ≤ 20% 买入
PE_SELL_THRESHOLD = 80.0          # 分位数 ≥ 80% 卖出
LOOKBACK_YEARS = 10
MIN_PE_DAYS = 252                 # PE 样本不足则跳过调仓
# 实盘调仓时刻；Backtrader 仅有日线时，用「前一日 PE + 当日开盘价」近似 9:35 决策
REBALANCE_TIME = "09:35"

INITIAL_CASH = 200_000.0
COMMISSION_RATE = 0.0003          # 佣金万三
MIN_COMMISSION = 5.0
STAMP_TAX_RATE = 0.001            # 卖出印花税
# order_target_percent(1.0) 按市值满仓算股数，不含佣金 → 常因资金不足被拒（Margin）
FULL_POSITION_TARGET = 0.995      # 预留约 0.5% 给买入佣金
# 早盘按开盘价满仓时，预留佣金与轻微滑点
OPEN_EXEC_BUFFER = 0.005          # 按 open×(1+0.5%) 估可买股数

BACKTEST_START = "2015-01-01"
BACKTEST_END = None               # None = 拉到最近
# 空仓期间模拟买入国债：按年化收益率对现金逐日计息（约 252 个交易日/年）
GOV_BOND_ANNUAL_RATE = 0.025    # 2.5%，可用 --bond-rate 覆盖
TRADING_DAYS_PER_YEAR = 252

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
PE_CACHE_FILE = os.path.join(CACHE_DIR, "hs300_pe_median.csv")
MAX_CONSTITUENTS = None           # None=全部约300只；可设 50 加快调试


# =============================================================================
# 二、Baostock 数据层
# =============================================================================
class BaostockSession:
    """上下文管理器：自动 login / logout，避免忘记关闭连接。"""

    def __enter__(self):
        lg = bs.login()
        if lg.error_code != "0":
            raise RuntimeError(f"Baostock 登录失败: {lg.error_msg}")
        return self

    def __exit__(self, *args):
        bs.logout()


def _result_to_df(rs) -> pd.DataFrame:
    """把 Baostock 的 ResultSet 转成 DataFrame。"""
    rows: List[list] = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    if rs.error_code != "0":
        raise RuntimeError(f"Baostock 查询失败: {rs.error_msg}")
    return pd.DataFrame(rows, columns=rs.fields)


def fetch_hs300_codes(as_of_date: str = HS300_QUERY_DATE) -> List[str]:
    """
    获取沪深300 成分股代码列表。
    query_hs300_stocks(date) 返回该日指数成分。
    """
    rs = bs.query_hs300_stocks(date=as_of_date)
    df = _result_to_df(rs)
    return df["code"].tolist()


def fetch_kline_daily(
    code: str,
    start_date: str,
    end_date: str,
    fields: str = "date,open,high,low,close,volume",
    adjustflag: str = "3",
) -> pd.DataFrame:
    """
    拉取日 K 线。adjustflag: 1不复权 2前复权 3后复权。
    指数建议用 3；仅 close 时更快（避免部分字段导致响应变慢）。
    """
    rs = bs.query_history_k_data_plus(
        code,
        fields,
        start_date=start_date,
        end_date=end_date,
        frequency="d",
        adjustflag=adjustflag,
    )
    df = _result_to_df(rs)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    for col in ("open", "high", "low", "close", "volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.sort_values("date").set_index("date")
    return df


def fetch_stock_pe_series(
    code: str,
    start_date: str,
    end_date: str,
) -> pd.Series:
    """单只股票日频 peTTM（滚动市盈率）。"""
    rs = bs.query_history_k_data_plus(
        code,
        "date,peTTM",
        start_date=start_date,
        end_date=end_date,
        frequency="d",
        adjustflag="3",
    )
    df = _result_to_df(rs)
    if df.empty:
        return pd.Series(dtype=float)
    df["date"] = pd.to_datetime(df["date"])
    s = pd.to_numeric(df["peTTM"], errors="coerce")
    s.index = df["date"]
    return s.replace(0, np.nan).dropna()


def build_hs300_median_pe(
    start_date: str,
    end_date: str,
    constituents: Optional[List[str]] = None,
    use_cache: bool = True,
) -> pd.Series:
    """
    合成「沪深300 近似 PE」= 成分股 peTTM 的横截面中位数。

    为何用中位数：与乐咕等平台的指数 PE 口径不同，但可反映整体估值水平，
    且 Baostock 对指数本身不提供有效 peTTM。
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    if use_cache and os.path.isfile(PE_CACHE_FILE):
        cached = pd.read_csv(PE_CACHE_FILE, parse_dates=["date"], index_col="date")
        col = cached.columns[0]
        s = cached[col].astype(float)
        s = s.loc[(s.index >= pd.Timestamp(start_date)) & (s.index <= pd.Timestamp(end_date))]
        if len(s) >= MIN_PE_DAYS:
            print(f"[缓存] 已加载 PE 中位数 {len(s)} 条: {PE_CACHE_FILE}")
            return s

    if constituents is None:
        constituents = fetch_hs300_codes()
    if MAX_CONSTITUENTS:
        constituents = constituents[: MAX_CONSTITUENTS]

    pe_list: List[pd.Series] = []
    total = len(constituents)
    for i, code in enumerate(constituents, 1):
        try:
            s = fetch_stock_pe_series(code, start_date, end_date)
            if not s.empty:
                pe_list.append(s.rename(code))
        except Exception as e:
            print(f"  [跳过] {code}: {e}")
        if i % 30 == 0 or i == total:
            print(f"  PE 下载进度 {i}/{total}")

    if not pe_list:
        raise RuntimeError("未能获取任何成分股 PE 数据")

    panel = pd.concat(pe_list, axis=1)
    median_pe = panel.median(axis=1).dropna()
    median_pe = median_pe.sort_index()
    median_pe.to_frame("pe_median").to_csv(PE_CACHE_FILE)
    print(f"[已缓存] PE 中位数写入 {PE_CACHE_FILE}")
    return median_pe


def scale_index_prices_to_etf_like(df: pd.DataFrame, scale: float = INDEX_TO_ETF_PRICE_SCALE) -> pd.DataFrame:
    """
    将指数点位换算为近似 ETF 价格量级。
    涨跌幅不变，仅改变绝对价格，便于 Backtrader 按手下单。
    """
    out = df.copy()
    for col in ("open", "high", "low", "close"):
        if col in out.columns:
            out[col] = out[col] / scale
    return out


def merge_price_and_pe(price_df: pd.DataFrame, pe_series: pd.Series) -> pd.DataFrame:
    """把 PE 序列按交易日向前对齐到行情表（当日用最近可得 PE）。"""
    df = scale_index_prices_to_etf_like(price_df)
    pe = pe_series.reindex(df.index, method="ffill")
    df["pe"] = pe
    return df.dropna(subset=["close", "pe"])


# =============================================================================
# 三、信号计算（与原脚本相同数学含义）
# =============================================================================
def slice_pe_window(pe_series: pd.Series, as_of: pd.Timestamp, years: int) -> pd.Series:
    end = pd.Timestamp(as_of).normalize()
    start = end - pd.DateOffset(years=years)
    return pe_series.loc[(pe_series.index >= start) & (pe_series.index <= end)].dropna()


def calc_percentile(history: pd.Series, value: float) -> float:
    """经验分位数：历史中有多少比例严格小于当前值。"""
    if history.empty:
        return 50.0
    return float((history < value).sum() / len(history) * 100.0)


def signal_from_percentile(pct: float) -> str:
    if pct <= PE_BUY_THRESHOLD:
        return "BUY"
    if pct >= PE_SELL_THRESHOLD:
        return "SELL"
    return "HOLD"


def calc_annualized_return(
    initial: float,
    final: float,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> float:
    """按日历天数计算年化收益率 (final/initial)^(365.25/天数) - 1。"""
    if initial <= 0 or final <= 0:
        return 0.0
    days = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    years = days / 365.25
    return (final / initial) ** (1.0 / years) - 1.0


# =============================================================================
# 四、Backtrader：A 股费用 + 自定义行情（带 PE 列）
# =============================================================================
class AShareCommission(bt.CommInfoBase):
    """
    A 股佣金 + 卖出印花税。
    Backtrader 默认只有佣金；卖出时额外扣 stamp_duty。
    """

    params = (
      ("stamp_duty", STAMP_TAX_RATE),
      ("commission", COMMISSION_RATE),
      ("stocklike", True),
      ("commtype", bt.CommInfoBase.COMM_PERC),
      ("percabs", True),
  )

    def _getcommission(self, size, price, pseudoexec):
        turnover = abs(size) * price
        comm = max(turnover * self.p.commission, MIN_COMMISSION)
        if size < 0:  # 卖出
            comm += turnover * self.p.stamp_duty
        return comm


class PandasDataWithPE(bt.feeds.PandasData):
    """
    扩展 PandasData，增加一条 pe 线供策略读取。
    策略里用 self.data.pe[0] 取当日 PE（实际在调仓日才用）。
    """
    lines = ("pe",)
    params = (("pe", -1),)


class HS300PEPercentileStrategy(bt.Strategy):
    """
    每个交易日调仓（近似聚宽 run_daily(time='09:35')）。

    执行流程（每个 next() = 一个交易日）：
      1. 用「上一交易日」已知的 PE（9:35 尚无当日收盘 PE）算分位数
      2. 分位数 ≤20% 且空仓 → 按当日开盘价满仓
         分位数 ≥80% 且有仓 → 按当日开盘价清仓
      3. 中间区域 HOLD，保持原仓位
    """

    params = (
        ("pe_buy", PE_BUY_THRESHOLD),
        ("pe_sell", PE_SELL_THRESHOLD),
        ("lookback_years", LOOKBACK_YEARS),
        ("pe_history", None),  # 传入完整 PE Series，在策略内算分位数
        ("printlog", True),
        ("printlog_daily", False),  # True=每个交易日打印；False=仅 BUY/SELL/成交
        ("trades_only", False),     # True=仅打印实际下单与成交（见 --trades-only）
        ("bond_idle", False),       # True=空仓时现金按国债年化收益率逐日计息
        ("bond_annual_rate", GOV_BOND_ANNUAL_RATE),
    )

    def __init__(self):
        self.pe_history: pd.Series = self.p.pe_history
        self.order = None
        self.last_signal: Optional[str] = None
        self.trade_records: List[dict] = []
        self.bond_interest_total: float = 0.0

    def log(self, txt: str) -> None:
        if self.p.printlog:
            dt = self.data.datetime.date(0)
            print(f"【{dt}】{txt}")

    def _pe_for_signal(self) -> float:
        """9:35 使用上一交易日收盘后可得的 PE（日线回测取 pe[-1]）。"""
        if len(self) > 1:
            return float(self.data.pe[-1])
        return float(self.data.pe[0])

    def _order_all_in(self) -> Optional[bt.Order]:
        """按当日开盘价（近似 9:35 成交价）尽可能满仓买入。"""
        cash = self.broker.getcash()
        price = float(self.data.open[0])
        if price <= 0 or cash <= 0:
            return None
        comminfo = self.broker.getcommissioninfo(self.data)
        est_comm = max(cash * comminfo.p.commission, MIN_COMMISSION)
        exec_price = price * (1.0 + OPEN_EXEC_BUFFER)
        size = int((cash - est_comm - 1.0) / exec_price)
        if size <= 0:
            return None
        return self.buy(size=size)

    def _accrue_bond_interest_on_idle_cash(self) -> None:
        """空仓日：现金按国债年化收益率计单日利息（复利通过逐日 add_cash 实现）。"""
        if not self.p.bond_idle or self.getposition(self.data).size != 0:
            return
        cash = self.broker.getcash()
        if cash <= 0:
            return
        daily_rate = float(self.p.bond_annual_rate) / TRADING_DAYS_PER_YEAR
        interest = cash * daily_rate
        if interest > 0:
            self.broker.add_cash(interest)
            self.bond_interest_total += interest

    def next(self):
        if self.order:
            return

        self._accrue_bond_interest_on_idle_cash()

        cur = self.data.datetime.date(0)
        # ----- 步骤 A：取「昨日 PE」与历史窗口，算分位数 -----
        current_pe = self._pe_for_signal()
        as_of = pd.Timestamp(cur)
        if len(self) > 1:
            as_of = pd.Timestamp(self.data.datetime.date(-1))
        window = slice_pe_window(self.pe_history, as_of, self.p.lookback_years)

        if len(window) < MIN_PE_DAYS:
            return

        pe_pct = calc_percentile(window, current_pe)
        sig = signal_from_percentile(pe_pct)
        pos = self.getposition(self.data).size
        will_trade = (sig == "BUY" and pos == 0) or (sig == "SELL" and pos > 0)

        if self.p.trades_only:
            if will_trade:
                self.log(
                    f"[{REBALANCE_TIME}] PE={current_pe:.2f} 分位={pe_pct:.1f}% "
                    f"信号={sig} 持仓={int(pos)} 总资产={self.broker.getvalue():,.0f}"
                )
        elif self.p.printlog and (
            self.p.printlog_daily
            or sig in ("BUY", "SELL")
            or (self.last_signal is not None and sig != self.last_signal)
        ):
            self.log(
                f"[{REBALANCE_TIME}] PE={current_pe:.2f} 分位={pe_pct:.1f}% "
                f"信号={sig} 持仓={int(pos)} 总资产={self.broker.getvalue():,.0f}"
            )
        self.last_signal = sig

        # ----- 步骤 B：按信号在当日开盘价调仓 -----
        if sig == "BUY" and pos == 0:
            self.order = self._order_all_in()
            if self.order is None:
                self.order = self.order_target_percent(target=FULL_POSITION_TARGET)
            self.log(f">>> [{REBALANCE_TIME}] 满仓买入")
        elif sig == "SELL" and pos > 0:
            self.order = self.close()
            self.log(f">>> [{REBALANCE_TIME}] 清仓卖出")

    def notify_order(self, order):
        if order.status in (order.Submitted, order.Accepted):
            return
        if order.status == order.Completed:
            action = "买入" if order.isbuy() else "卖出"
            self.log(
                f"成交 {action} 价={order.executed.price:.3f} "
                f"量={abs(order.executed.size):.0f} 持仓={int(self.getposition().size)}"
            )
            if self.p.trades_only:
                self.trade_records.append(
                    {
                        "date": self.data.datetime.date(0),
                        "side": action,
                        "price": float(order.executed.price),
                        "size": int(abs(order.executed.size)),
                        "value": float(order.executed.value),
                        "commission": float(order.executed.comm),
                    }
                )
        elif order.status in (order.Margin, order.Rejected, order.Canceled):
            reason = bt.Order.Status[order.status]
            side = "买入" if order.isbuy() else "卖出"
            self.log(f"订单未成交 [{reason}] {side} 申报量={abs(order.size):.0f}")
        # 订单进入终态后必须释放，否则 next() 里 if self.order 会一直跳过调仓
        if order.status in (order.Completed, order.Canceled, order.Margin, order.Rejected):
            self.order = None


def print_backtest_metrics(
    label: str,
    initial: float,
    final: float,
    start: pd.Timestamp,
    end: pd.Timestamp,
    max_drawdown: float,
    sharpe: Optional[float],
    bond_interest: float = 0.0,
) -> None:
    """打印单组回测的累计/年化收益等指标。"""
    cum_pct = (final / initial - 1.0) * 100.0
    ann_pct = calc_annualized_return(initial, final, start, end) * 100.0
    days = (pd.Timestamp(end) - pd.Timestamp(start)).days
    print(f"\n--- {label} ---")
    print(f"  期末资产: {final:,.2f}")
    print(f"  累计收益: {cum_pct:.2f}%")
    print(f"  年化收益: {ann_pct:.2f}%  （区间 {days} 天）")
    print(f"  最大回撤: {max_drawdown:.2f}%")
    if sharpe is not None:
        print(f"  夏普比率: {sharpe:.2f}")
    else:
        print("  夏普比率: N/A")
    if bond_interest > 0:
        print(f"  空仓国债利息累计: {bond_interest:,.2f}")


def print_dual_backtest_comparison(
    base: dict,
    with_bond: dict,
    bond_rate: float,
) -> None:
    """对比「空仓现金」与「空仓买国债」两套结果。"""
    print("\n" + "=" * 50)
    print("  策略对比：空仓现金  vs  空仓配置国债")
    print("=" * 50)
    print_backtest_metrics(
        "① 空仓资金不计息（原策略）",
        base["initial"],
        base["final"],
        base["start"],
        base["end"],
        base["max_dd"],
        base["sharpe"],
    )
    print_backtest_metrics(
        f"② 空仓按国债年化 {bond_rate * 100:.2f}% 计息",
        with_bond["initial"],
        with_bond["final"],
        with_bond["start"],
        with_bond["end"],
        with_bond["max_dd"],
        with_bond["sharpe"],
        with_bond.get("bond_interest", 0.0),
    )
    extra = with_bond["final"] - base["final"]
    extra_pct = (with_bond["final"] / base["final"] - 1.0) * 100.0 if base["final"] > 0 else 0.0
    ann_diff = (
        calc_annualized_return(
            base["initial"], with_bond["final"], base["start"], base["end"]
        )
        - calc_annualized_return(
            base["initial"], base["final"], base["start"], base["end"]
        )
    ) * 100.0
    print(f"\n  国债增强：期末多 {extra:,.2f} 元（+{extra_pct:.2f}% vs ①）")
    print(f"  年化收益提升约: {ann_diff:+.2f} 个百分点")


def print_trades_summary(strat: HS300PEPercentileStrategy) -> None:
    """--trades-only 模式下，回测结束后打印成交汇总表。"""
    records = strat.trade_records
    print("\n========== 成交汇总 (--trades-only) ==========")
    if not records:
        print("  （无成交记录）")
        return
    print(f"  共 {len(records)} 笔")
    print(f"  {'日期':<12} {'方向':<4} {'价格':>8} {'数量':>8} {'成交额':>14} {'佣金':>8}")
    print("  " + "-" * 58)
    for r in records:
        print(
            f"  {r['date']} {r['side']:<4} {r['price']:>8.3f} "
            f"{r['size']:>8} {r['value']:>14,.0f} {r['commission']:>8.2f}"
        )


# =============================================================================
# 五、组装 Cerebro 并运行回测
# =============================================================================
def run_backtrader(
    ohlc_pe: pd.DataFrame,
    pe_series: pd.Series,
    start: str = BACKTEST_START,
    end: Optional[str] = None,
    plot: bool = False,
    printlog_daily: bool = False,
    trades_only: bool = False,
    bond_idle: bool = False,
    bond_annual_rate: float = GOV_BOND_ANNUAL_RATE,
    quiet: bool = False,
) -> dict:
    """
    Cerebro = Backtrader 的「发动机」：
      - 加载数据 feed
      - 挂载策略
      - 设置资金、手续费
      - 运行 run() 并可选绘图
    """
    df = ohlc_pe.copy()
    if end:
        df = df.loc[df.index <= pd.Timestamp(end)]
    df = df.loc[df.index >= pd.Timestamp(start)]

    # Backtrader 要求列名 open/high/low/close/volume；openinterest 可填 0
    feed_df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume", "pe"]].copy()
    feed_df["openinterest"] = 0.0
    feed_df = feed_df.dropna()

    cerebro = bt.Cerebro()
    data = PandasDataWithPE(dataname=feed_df)
    cerebro.adddata(data)

    log_enabled = not quiet
    cerebro.addstrategy(
        HS300PEPercentileStrategy,
        pe_history=pe_series,
        printlog=log_enabled,
        printlog_daily=printlog_daily and not trades_only and log_enabled,
        trades_only=trades_only and log_enabled,
        bond_idle=bond_idle,
        bond_annual_rate=bond_annual_rate,
    )

    cerebro.broker.setcash(INITIAL_CASH)
    cerebro.broker.addcommissioninfo(AShareCommission())
    # 当日开盘价撮合，对应 9:35 左右下单（需日线 open 价）
    cerebro.broker.set_coo(True)

    cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe", riskfreerate=0.02)

    bt_start = feed_df.index[0]
    bt_end = feed_df.index[-1]

    if not quiet:
        print(f"\n回测区间: {bt_start.date()} ~ {bt_end.date()}")
        print(f"初始资金: {INITIAL_CASH:,.0f}")
        print(
            f"调仓: 每交易日 {REBALANCE_TIME} | 买入≤{PE_BUY_THRESHOLD}% "
            f"卖出≥{PE_SELL_THRESHOLD}% | PE 取上一交易日"
        )
        if bond_idle:
            print(f"空仓国债: 年化 {bond_annual_rate * 100:.2f}%（按 {TRADING_DAYS_PER_YEAR} 交易日计息）")

    results = cerebro.run()
    strat = results[0]

    final = cerebro.broker.getvalue()
    dd = strat.analyzers.drawdown.get_analysis()
    sharpe = strat.analyzers.sharpe.get_analysis()
    sh = sharpe.get("sharperatio")

    summary = {
        "initial": INITIAL_CASH,
        "final": final,
        "start": bt_start,
        "end": bt_end,
        "max_dd": float(dd.max.drawdown),
        "sharpe": sh,
        "bond_interest": float(strat.bond_interest_total),
        "bond_idle": bond_idle,
        "strat": strat,
        "cerebro": cerebro,
    }

    if not quiet:
        title = "Backtrader 回测结果"
        if bond_idle:
            title += "（含空仓国债计息）"
        print(f"\n========== {title} ==========")
        print_backtest_metrics(
            "策略",
            INITIAL_CASH,
            final,
            bt_start,
            bt_end,
            summary["max_dd"],
            sh,
            summary["bond_interest"],
        )
        if trades_only:
            print_trades_summary(strat)

    if plot and not quiet:
        cerebro.plot(style="candlestick", iplot=False)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="沪深300 PE 分位数策略 (Baostock + Backtrader)")
    parser.add_argument("--start", default=BACKTEST_START)
    parser.add_argument("--end", default=BACKTEST_END)
    parser.add_argument("--plot", action="store_true", help="回测结束后画图")
    parser.add_argument(
        "--verbose-daily",
        action="store_true",
        help="打印每个交易日的 PE/信号（默认仅 BUY/SELL/成交）",
    )
    parser.add_argument(
        "--trades-only",
        action="store_true",
        help="仅打印实际调仓日（买入/卖出下单+成交）及末尾成交汇总表",
    )
    parser.add_argument("--refresh-pe", action="store_true", help="忽略 PE 缓存重新下载")
    parser.add_argument("--max-stocks", type=int, default=0, help="仅下载前 N 只成分股(调试)")
    parser.add_argument(
        "--skip-bond-compare",
        action="store_true",
        help="不运行「空仓买国债」对比回测（默认会跑两次并对比）",
    )
    parser.add_argument(
        "--bond-rate",
        type=float,
        default=GOV_BOND_ANNUAL_RATE,
        help=f"空仓国债年化收益率（默认 {GOV_BOND_ANNUAL_RATE * 100:.1f}%%）",
    )
    args = parser.parse_args()

    global MAX_CONSTITUENTS
    if args.max_stocks > 0:
        MAX_CONSTITUENTS = args.max_stocks

    end_date = args.end or datetime.today().strftime("%Y-%m-%d")
    pe_start = (pd.Timestamp(args.start) - pd.DateOffset(years=LOOKBACK_YEARS + 1)).strftime("%Y-%m-%d")

    with BaostockSession():
        print("1/3 下载沪深300 指数日线（作为回测标的）...")
        price_df = fetch_kline_daily(
            INDEX_CODE,
            pe_start,
            end_date,
            fields="date,open,high,low,close,volume",
        )
        if price_df.empty:
            raise RuntimeError(f"无法获取 {INDEX_CODE} 行情，请检查 Baostock 连接")
        print(f"     行情 {len(price_df)} 条")

        if args.refresh_pe and os.path.isfile(PE_CACHE_FILE):
            os.remove(PE_CACHE_FILE)

        print("2/3 合成沪深300 成分股 PE 中位数（首次较慢，会写缓存）...")
        pe_series = build_hs300_median_pe(
            pe_start,
            end_date,
            use_cache=not args.refresh_pe,
        )
        print(f"     PE {len(pe_series)} 条")

    print("3/3 合并数据并启动 Backtrader...")
    ohlc_pe = merge_price_and_pe(price_df, pe_series)
    print(
        f"\n说明: 回测标的为 {INDEX_CODE} 指数；实盘 ETF 为 {ETF_CODE_REAL}。"
        " Baostock 常无 ETF 日线，故用指数代替。\n"
    )
    run_kw = dict(
        start=args.start,
        end=args.end,
        plot=args.plot,
        printlog_daily=args.verbose_daily,
        trades_only=args.trades_only,
        bond_annual_rate=args.bond_rate,
    )
    base_result = run_backtrader(ohlc_pe, pe_series, bond_idle=False, **run_kw)

    if not args.skip_bond_compare:
        bond_kw = {k: v for k, v in run_kw.items() if k != "plot"}
        bond_result = run_backtrader(
            ohlc_pe, pe_series, bond_idle=True, quiet=True, plot=False, **bond_kw
        )
        print_dual_backtest_comparison(base_result, bond_result, args.bond_rate)


if __name__ == "__main__":
    main()

