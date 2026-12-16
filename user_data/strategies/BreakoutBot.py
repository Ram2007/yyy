import math
from pandas import DataFrame
import talib.abstract as ta
from freqtrade.strategy import IStrategy, informative, merge_informative_pair


def _pivot_pair(values, mask):
    """Last two confirmed pivot prices, forward-filled onto every row."""
    pv = values[mask]
    last = pv.reindex(values.index).ffill()
    prev = pv.shift(1).reindex(values.index).ffill()
    return last, prev


class BreakoutBot(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "5m"
    can_short = False
    minimal_roi = {"0": 100}      # no take-profit; exits come from the stop
    stoploss = -0.03
    use_custom_stoploss = True
    process_only_new_candles = True
    startup_candle_count = 400

    def informative_pairs(self):
        return [("BTC/USDT", "1h"), ("BTC/USDT", "5m")]

    # ---------- 1H: swing structure (2 candles each side, confirmed 2 bars late) ----------
    @informative("1h")
    def populate_indicators_1h(self, df: DataFrame, metadata: dict) -> DataFrame:
        h, l = df["high"], df["low"]
        is_sh = (h == h.rolling(5, center=True).max()).shift(2, fill_value=False)
        is_sl = (l == l.rolling(5, center=True).min()).shift(2, fill_value=False)
        df["sh_last"], df["sh_prev"] = _pivot_pair(h.shift(2), is_sh)
        df["sl_last"], df["sl_prev"] = _pivot_pair(l.shift(2), is_sl)
        df["trend_ok"] = (df["sh_last"] > df["sh_prev"]) & (df["sl_last"] > df["sl_prev"])
        return df

    # ---------- 15M: breakout of the 50-candle high, ignoring the last 3 ----------
    @informative("15m")
    def populate_indicators_15m(self, df: DataFrame, metadata: dict) -> DataFrame:
        level = df["high"].shift(3).rolling(50).max()
        df["level"] = level
        broke = df["close"] > level
        # no retests: skip if an earlier close in the window was already above the level
        prior = (df["close"].shift(1) > level).astype(float).rolling(50).max() > 0
        df["fresh"] = broke & ~prior
        df["extended"] = df["close"] > level * 1.03
        return df

    def populate_indicators(self, df: DataFrame, metadata: dict) -> DataFrame:
        # 5M indicators
        df["ema12"] = ta.EMA(df, timeperiod=12)
        df["ema26"] = ta.EMA(df, timeperiod=26)
        df["rsi"] = ta.RSI(df, timeperiod=14)
        macd = ta.MACD(df)
        df["macd"], df["macdsignal"] = macd["macd"], macd["macdsignal"]
        df["obv"] = ta.OBV(df)
        df["obv_ema20"] = ta.EMA(df["obv"], timeperiod=20)

        # Coin filters: 24h change (288 x 5m candles) and 24h volume relative to BTC
        df["chg24"] = df["close"].pct_change(288)
        df["qvol24"] = (df["close"] * df["volume"]).rolling(288).sum()

        btc1h = self.dp.get_pair_dataframe("BTC/USDT", "1h")
        btc1h["btc_ret_4h"] = btc1h["close"].pct_change(4)
        btc1h["btc_ret_1h"] = btc1h["close"].pct_change(1)
        df = merge_informative_pair(df, btc1h[["date", "btc_ret_4h", "btc_ret_1h"]],
                                    self.timeframe, "1h", ffill=True)
        btc5 = self.dp.get_pair_dataframe("BTC/USDT", "5m")
        btc5["btc_qvol24"] = (btc5["close"] * btc5["volume"]).rolling(288).sum()
        df = merge_informative_pair(df, btc5[["date", "btc_qvol24"]],
                                    self.timeframe, "5m", ffill=True)

        df["btc_ok"] = (df["btc_ret_4h_1h"] > -0.015) & (df["btc_ret_1h_1h"] > -0.01)
        df["volratio"] = df["qvol24"] / df["btc_qvol24_5m"]
        return df

    def populate_entry_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        trend_ok_1h = df["trend_ok_1h"].fillna(False).astype(bool)
        fresh_15m = df["fresh_15m"].fillna(False).astype(bool)
        extended_15m = df["extended_15m"].fillna(False).astype(bool)
        btc_ok = df["btc_ok"].fillna(False).astype(bool)

        df.loc[
            trend_ok_1h
            & fresh_15m
            & ~extended_15m
            & (df["close"] > df["ema26"])
            & (df["ema12"] > df["ema26"])
            & df["rsi"].between(52, 78)
            & (df["rsi"] > df["rsi"].shift(1))
            & (df["macd"] > df["macdsignal"])
            & (df["obv"] > df["obv_ema20"])
            & btc_ok
            & df["chg24"].between(-0.15, 0.20)
            & df["volratio"].between(0.002, 0.05),
            "enter_long",
        ] = 1
        return df

    def populate_exit_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df["exit_long"] = 0
        return df

    def custom_stoploss(self, pair, trade, current_time, current_rate,
                        current_profit, after_fill, **kwargs):
        steps = math.floor(current_profit / 0.05)
        if steps < 1:
            # Placeholder for the breakout-candle-low stop. Replace with the real
            # low if you store it in trade.custom_data at entry.
            return -0.03
        # +5% -> breakeven, +10% -> +5%, +15% -> +10%, ...
        locked = (steps - 1) * 0.05
        return (trade.open_rate * (1 + locked)) / current_rate - 1
