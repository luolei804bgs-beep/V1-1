# 克隆自聚宽文章：https://www.joinquant.com/post/65859
# 标题：四大搅屎棍策略--聚宽小市值经典策略
# 作者：钟情小市值 / 深浅 / MarioC（社区多版）
#
# 本文件在原文基础上增加「回测真实性验证」开关，便于在聚宽对比实验。
# 复制全文到聚宽研究/策略编辑器即可回测。
#
# ---------- 实验说明（建议跑 5 次回测，只改下面 3 行）----------
#
# | 实验           | SLIPPAGE_MODE   | LIMIT_UP_RULES | TIMING_FILTER |
# |----------------|-----------------|----------------|---------------|
# | 0 原文基准     | 'none'          | True           | True          |
# | 1 加滑点       | 'fixed_ratio'   | True           | True          |  （0.3% 按比例）
# | 1b 固定元滑点  | 'fixed'         | True           | True          |  （元/股，非百分比）
# | 2 关涨停规则   | 'none'          | False          | True          |
# | 3 关择时       | 'none'          | True           | False         |
# | 4 三项叠加     | 'fixed_ratio'   | False          | False         |
#
# 滑点：实验1 请用 fixed_ratio（按成交价 0.3%），不要用 fixed（那是元/股）

# ========== 回测验证开关（默认=原文基准，复制后先跑实验0对照）==========
SLIPPAGE_MODE = 'none'             # none | fixed_ratio | fixed | price_related
FIXED_SLIPPAGE = 0.003             # fixed_ratio：0.003=0.3%；fixed：0.003元/股
PRICE_RELATED_SLIPPAGE = 0.002     # price_related：按成交价比例

LIMIT_UP_RULES = True              # False=关闭「昨日涨停不卖」与 14:00 检查
TIMING_FILTER = True               # False=去掉四大行业判断，永远小市值选股

from jqdata import *
import numpy as np
import pandas as pd
import datetime


def initialize(context):
    set_benchmark('000985.XSHG')
    set_option('use_real_price', True)
    set_option('avoid_future_data', True)

    _setup_slippage()

    set_order_cost(
        OrderCost(
            open_tax=0,
            close_tax=0.001,
            open_commission=0.0003,
            close_commission=0.0003,
            close_today_commission=0,
            min_commission=5,
        ),
        type='stock',
    )

    log.set_level('order', 'error')

    g.stock_num = 10
    g.hold_list = []
    g.yesterday_HL_list = []
    g.num = 1

    # 记录当前验证配置（日志里可核对）
    g.slippage_mode = SLIPPAGE_MODE
    g.limit_up_rules = LIMIT_UP_RULES
    g.timing_filter = TIMING_FILTER
    log.info(
        '验证配置 slippage=%s limit_up_rules=%s timing_filter=%s'
        % (SLIPPAGE_MODE, LIMIT_UP_RULES, TIMING_FILTER)
    )

    run_daily(prepare_stock_list, '9:05')
    run_weekly(weekly_adjustment, 1, '9:30')
    if LIMIT_UP_RULES:
        run_daily(check_limit_up, '14:00')


def _setup_slippage():
    # 注意：FixedSlippage 单位是「元/股」，不是百分比；百分比请用 price_related / fixed_ratio
    if SLIPPAGE_MODE == 'none':
        set_slippage(FixedSlippage(0))
    elif SLIPPAGE_MODE == 'fixed':
        set_slippage(FixedSlippage(FIXED_SLIPPAGE))
    elif SLIPPAGE_MODE == 'fixed_ratio':
        set_slippage(PriceRelatedSlippage(FIXED_SLIPPAGE))
    elif SLIPPAGE_MODE == 'price_related':
        set_slippage(PriceRelatedSlippage(PRICE_RELATED_SLIPPAGE))
    else:
        log.error('SLIPPAGE_MODE 无效，已回退为 0 滑点')
        set_slippage(FixedSlippage(0))


SW1 = {
    '801010': '农林牧渔I',
    '801020': '采掘I',
    '801030': '化工I',
    '801040': '钢铁I',
    '801050': '有色金属I',
    '801060': '建筑建材I',
    '801070': '机械设备I',
    '801080': '电子I',
    '801090': '交运设备I',
    '801100': '信息设备I',
    '801110': '家用电器I',
    '801120': '食品饮料I',
    '801130': '纺织服装I',
    '801140': '轻工制造I',
    '801150': '医药生物I',
    '801160': '公用事业I',
    '801170': '交通运输I',
    '801180': '房地产I',
    '801190': '金融服务I',
    '801200': '商业贸易I',
    '801210': '休闲服务I',
    '801220': '信息服务I',
    '801230': '综合I',
    '801710': '建筑材料I',
    '801720': '建筑装饰I',
    '801730': '电气设备I',
    '801740': '国防军工I',
    '801750': '计算机I',
    '801760': '传媒I',
    '801770': '通信I',
    '801780': '银行I',
    '801790': '非银金融I',
    '801880': '汽车I',
    '801890': '机械设备I',
    '801950': '煤炭I',
    '801960': '石油石化I',
    '801970': '环保I',
    '801980': '美容护理I',
}


def prepare_stock_list(context):
    g.hold_list = []
    for position in list(context.portfolio.positions.values()):
        g.hold_list.append(position.security)

    g.yesterday_HL_list = []
    if not LIMIT_UP_RULES:
        return

    if not g.hold_list:
        return

    df = get_price(
        g.hold_list,
        end_date=context.previous_date,
        frequency='daily',
        fields=['close', 'high_limit'],
        count=1,
        panel=False,
        fill_paused=False,
    )
    if df is None or len(df) == 0:
        return
    df = df[df['close'] == df['high_limit']]
    g.yesterday_HL_list = list(df.code)


industry_code = [
    '801010', '801020', '801030', '801040', '801050', '801080', '801110',
    '801120', '801130', '801140', '801150', '801160', '801170', '801180',
    '801200', '801210', '801230', '801710', '801720', '801730', '801740',
    '801750', '801760', '801770', '801780', '801790', '801880', '801890',
]


def industry(stockList, industry_code, date):
    i_Constituent_Stocks = {}
    for i in industry_code:
        temp = get_industry_stocks(i, date)
        i_Constituent_Stocks[i] = list(set(temp).intersection(set(stockList)))
    count_dict = {}
    for name, content_list in i_Constituent_Stocks.items():
        count_dict[name] = len(content_list)
    return count_dict


def getStockIndustry(p_stocks, p_industries_type, p_day):
    dict_stk_2_ind = {}
    stocks_industry_dict = get_industry(p_stocks, date=p_day)
    for stock in stocks_industry_dict:
        if p_industries_type in stocks_industry_dict[stock]:
            dict_stk_2_ind[stock] = stocks_industry_dict[stock][p_industries_type]['industry_code']
    return pd.Series(dict_stk_2_ind)


def _pick_small_cap_stocks(context):
    """原文开仓分支：小市值 + 基本面过滤（与择时开关无关）。"""
    today = context.current_dt
    S_stocks = get_index_stocks('399101.XSHE', today) or []
    if not S_stocks:
        return []
    stocks = filter_kcbj_stock(list(S_stocks))
    choice = filter_st_stock(stocks)
    choice = filter_new_stock(context, choice)
    if not choice:
        return []
    q = query(valuation.code).filter(
        valuation.code.in_(choice),
        indicator.roe > 0.15,
        indicator.roa > 0.10,
    ).order_by(valuation.market_cap.asc()).limit(g.stock_num)
    df = get_fundamentals(q, date=context.previous_date)
    if df is None or len(df) == 0:
        return []
    BIG_stock_list = list(df['code'])
    BIG_stock_list = filter_paused_stock(BIG_stock_list)
    BIG_stock_list = filter_limitup_stock(context, BIG_stock_list)
    return filter_limitdown_stock(context, BIG_stock_list)


def _norm_industry_code(code):
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return None
    return str(code).split('.')[0]


def _industry_name(code):
    c = _norm_industry_code(code)
    if c is None:
        return '未知行业'
    return SW1.get(c, c)


def get_stock_list(context):
    yesterday = context.previous_date
    today = context.current_dt

    if not TIMING_FILTER:
        return _pick_small_cap_stocks(context)

    try:
        initial_list = get_index_stocks('000985.XSHG', today) or []
        if not initial_list:
            return []

        p_count = 1
        p_industries_type = 'sw_l1'
        h = get_price(
            initial_list,
            end_date=yesterday,
            frequency='1d',
            fields=['close'],
            count=p_count + 20,
            panel=False,
        )
        if h is None or len(h) == 0:
            return []

        h['date'] = pd.DatetimeIndex(h.time).date
        df_close = h.pivot(index='code', columns='date', values='close').dropna(axis=0)
        if df_close.shape[1] < 20:
            return []

        df_ma20 = df_close.rolling(window=20, axis=1).mean().iloc[:, -p_count:]
        df_bias = df_close.iloc[:, -p_count:].copy()
        df_bias = df_bias > df_ma20

        s_stk_2_ind = getStockIndustry(
            p_stocks=initial_list,
            p_industries_type=p_industries_type,
            p_day=yesterday,
        )
        df_bias['industry_code'] = s_stk_2_ind
        df_bias = df_bias[df_bias['industry_code'].notnull()]

        if len(df_bias) == 0:
            return []

        grp_sum = df_bias.groupby('industry_code').sum()
        grp_cnt = df_bias.groupby('industry_code').count()
        df_ratio = ((grp_sum * 100.0) / grp_cnt).round()

        col = datetime.date(yesterday.year, yesterday.month, yesterday.day)
        if col not in df_ratio.columns:
            col = df_ratio.columns[-1]

        day_ratio = df_ratio[col].dropna()
        if len(day_ratio) == 0:
            return []

        top_values = day_ratio.nlargest(g.num)
        I = [_norm_industry_code(c) for c in top_values.index.tolist()]
        I = [c for c in I if c is not None]
        if not I:
            return []

        name_list = [_industry_name(code) for code in I]
        print(name_list)
        print('全市场宽度：', float(df_ratio.sum(axis=0).mean()))

        # 与原文一致：四大搅屎棍（银行/有色/钢铁/煤炭）在最强行业则空仓
        if (
            '801780' not in I
            and '801050' not in I
            and '801950' not in I
            and '801040' not in I
        ):
            return _pick_small_cap_stocks(context)

        print('跑')
        return []
    except Exception as e:
        log.error('get_stock_list 异常: %s' % e)
        return []


def weekly_adjustment(context):
    target_B = get_stock_list(context) or []

    for stock in list(g.hold_list):
        exempt = LIMIT_UP_RULES and (stock in g.yesterday_HL_list)
        if stock not in target_B and not exempt:
            pos = context.portfolio.positions.get(stock)
            if pos is not None and pos.total_amount > 0:
                close_position(pos)

    position_count = len(context.portfolio.positions)
    target_num = len(target_B)
    if target_num <= position_count:
        return

    buy_num = min(len(target_B), g.stock_num * g.num - position_count)
    if buy_num <= 0 or context.portfolio.cash <= 0:
        return

    value = context.portfolio.cash / buy_num
    for stock in target_B:
        if stock in context.portfolio.positions:
            continue
        if open_position(stock, value):
            if len(context.portfolio.positions) >= target_num:
                break


def check_limit_up(context):
    if not LIMIT_UP_RULES:
        return

    now_time = context.current_dt
    if not g.yesterday_HL_list:
        return

    for stock in list(g.yesterday_HL_list):
        pos = context.portfolio.positions.get(stock)
        if pos is None or pos.total_amount <= 0:
            continue
        current_data = get_price(
            stock,
            end_date=now_time,
            frequency='1m',
            fields=['close', 'high_limit'],
            skip_paused=False,
            fq='pre',
            count=1,
            panel=False,
            fill_paused=True,
        )
        if current_data is None or len(current_data) == 0:
            continue
        if current_data.iloc[0, 0] < current_data.iloc[0, 1]:
            log.info('[%s]涨停打开，卖出' % stock)
            close_position(pos)
        else:
            log.info('[%s]涨停，继续持有' % stock)


def order_target_value_(security, value):
    if value == 0:
        log.debug('Selling out %s' % security)
    else:
        log.debug('Order %s to value %f' % (security, value))
    return order_target_value(security, value)


def open_position(security, value):
    order = order_target_value_(security, value)
    if order is not None and order.filled > 0:
        return True
    return False


def close_position(position):
    security = position.security
    order = order_target_value_(security, 0)
    if order is not None:
        if order.status == OrderStatus.held and order.filled == order.amount:
            return True
    return False


def filter_paused_stock(stock_list):
    current_data = get_current_data()
    return [s for s in stock_list if not current_data[s].paused]


def filter_st_stock(stock_list):
    current_data = get_current_data()
    return [
        s
        for s in stock_list
        if not current_data[s].is_st
        and 'ST' not in current_data[s].name
        and '*' not in current_data[s].name
        and '退' not in current_data[s].name
    ]


def filter_kcbj_stock(stock_list):
    out = []
    for stock in stock_list:
        if stock[0] == '4' or stock[0] == '8' or stock[:2] == '68' or stock[0] == '3':
            continue
        out.append(stock)
    return out


def filter_limitup_stock(context, stock_list):
    if not stock_list:
        return []
    last_prices = history(1, unit='1m', field='close', security_list=stock_list)
    current_data = get_current_data()
    out = []
    for s in stock_list:
        if s in context.portfolio.positions:
            out.append(s)
            continue
        try:
            if last_prices[s][-1] < current_data[s].high_limit:
                out.append(s)
        except Exception:
            pass
    return out


def filter_limitdown_stock(context, stock_list):
    if not stock_list:
        return []
    last_prices = history(1, unit='1m', field='close', security_list=stock_list)
    current_data = get_current_data()
    out = []
    for s in stock_list:
        if s in context.portfolio.positions:
            out.append(s)
            continue
        try:
            if last_prices[s][-1] > current_data[s].low_limit:
                out.append(s)
        except Exception:
            pass
    return out


def filter_new_stock(context, stock_list):
    yesterday = context.previous_date
    return [
        s
        for s in stock_list
        if not yesterday - get_security_info(s).start_date < datetime.timedelta(days=375)
    ]
