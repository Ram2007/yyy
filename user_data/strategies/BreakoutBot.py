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
    can_short = True
    minimal_roi = {"0": 100}      # no take-profit; exits come from the stop
    stoploss = -0.05              # fallback only; real stop is custom_stoploss (1 ATR)
    use_custom_stoploss = True
    process_only_new_candles = True
    startup_candle_count = 400

    # ---- settings ----
    LEVERAGE = 1.0                # 1x
    ATR_PERIOD = 14
    ATR_MULT = 1.0                # initial stop = 1 ATR from entry

    def informative_pairs(self):
        return [("BTC/USDT:USDT", "1h")]

    def leverage(self, pair, current_time, current_rate, proposed_leverage,
                 max_leverage, entry_side, **kwargs) -> float:
        return self.LEVERAGE

    # ---------- 1H: swing structure (2 candles each side, confirmed 2 bars late) ----------
    @informative("1h")
    def populate_indicators_1h(self, df: DataFrame, metadata: dict) -> DataFrame:
        h, l = df["high"], df["low"]
        is_sh = (h == h.rolling(5, center=True).max()).shift(2, fill_value=False)
        is_sl = (l == l.rolling(5, center=True).min()).shift(2, fill_value=False)
        df["sh_last"], df["sh_prev"] = _pivot_pair(h.shift(2), is_sh)
        df["sl_last"], df["sl_prev"] = _pivot_pair(l.shift(2), is_sl)
        # Lower highs + lower lows (short) / higher highs + higher lows (long)
        df["trend_down"] = (df["sh_last"] < df["sh_prev"]) & (df["sl_last"] < df["sl_prev"])
        df["trend_up"] = (df["sh_last"] > df["sh_prev"]) & (df["sl_last"] > df["sl_prev"])
        return df

    # ---------- 15M: breakout levels, ignoring the last 3 candles ----------
    @informative("15m")
    def populate_indicators_15m(self, df: DataFrame, metadata: dict) -> DataFrame:
        # Short: breakdown below the 50-candle low
        level = df["low"].shift(3).rolling(50).min()
        df["level"] = level
        broke = df["close"] < level
        prior = (df["close"].shift(1) < level).astype(float).rolling(50).max() > 0
        df["fresh"] = broke & ~prior
        df["extended"] = df["close"] < level * 0.97

        # Long: breakout above the 50-candle high
        level_hi = df["high"].shift(3).rolling(50).max()
        df["level_hi"] = level_hi
        broke_up = df["close"] > level_hi
        prior_up = (df["close"].shift(1) > level_hi).astype(float).rolling(50).max() > 0
        df["fresh_up"] = broke_up & ~prior_up
        df["extended_up"] = df["close"] > level_hi * 1.03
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
        df["atr"] = ta.ATR(df, timeperiod=self.ATR_PERIOD)

        # Coin filter: 24h change (288 x 5m candles)
        df["chg24"] = df["close"].pct_change(288)

        # BTC filter (1H returns)
        btc1h = self.dp.get_pair_dataframe("BTC/USDT:USDT", "1h")
        btc1h["btc_ret_4h"] = btc1h["close"].pct_change(4)
        btc1h["btc_ret_1h"] = btc1h["close"].pct_change(1)
        df = merge_informative_pair(df, btc1h[["date", "btc_ret_4h", "btc_ret_1h"]],
                                    self.timeframe, "1h", ffill=True)

        # Shorts blocked when BTC rose >1.5% over 4H or >1% over 1H
        df["btc_ok_short"] = (df["btc_ret_4h_1h"] < 0.015) & (df["btc_ret_1h_1h"] < 0.01)
        # Longs blocked when BTC fell >1.5% over 4H or >1% over 1H
        df["btc_ok_long"] = (df["btc_ret_4h_1h"] > -0.015) & (df["btc_ret_1h_1h"] > -0.01)
        return df

    def populate_entry_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        trend_down_1h = df["trend_down_1h"].fillna(False).astype(bool)
        trend_up_1h = df["trend_up_1h"].fillna(False).astype(bool)
        fresh_15m = df["fresh_15m"].fillna(False).astype(bool)
        extended_15m = df["extended_15m"].fillna(False).astype(bool)
        fresh_up_15m = df["fresh_up_15m"].fillna(False).astype(bool)
        extended_up_15m = df["extended_up_15m"].fillna(False).astype(bool)
        btc_ok_short = df["btc_ok_short"].fillna(False).astype(bool)
        btc_ok_long = df["btc_ok_long"].fillna(False).astype(bool)

        short_cond = (
            trend_down_1h
            & fresh_15m
            & ~extended_15m
            & (df["close"] < df["ema26"])
            & (df["ema12"] < df["ema26"])
            & df["rsi"].between(22, 48)
            & (df["rsi"] < df["rsi"].shift(1))
            & (df["macd"] < df["macdsignal"])
            & (df["obv"] < df["obv_ema20"])
            & btc_ok_short
            & df["chg24"].between(-0.15, 0.0)
        )

        long_cond = (
            trend_up_1h
            & fresh_up_15m
            & ~extended_up_15m
            & (df["close"] > df["ema26"])
            & (df["ema12"] > df["ema26"])
            & df["rsi"].between(52, 78)
            & (df["rsi"] > df["rsi"].shift(1))
            & (df["macd"] > df["macdsignal"])
            & (df["obv"] > df["obv_ema20"])
            & btc_ok_long
            & (df["chg24"] < 0.15)          # no minimum, below +15%
        )

        df.loc[short_cond, "enter_short"] = 1
        df.loc[long_cond, "enter_long"] = 1
        return df

    def populate_exit_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df["exit_long"] = 0
        df["exit_short"] = 0
        return df

    # ---------- stop logic ----------
    def _entry_atr(self, pair, trade):
        """ATR of the signal candle (the last candle before the trade opened)."""
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None
        before = df[df["date"] < trade.open_date_utc]
        if before.empty:
            return None
        atr = before["atr"].iloc[-1]
        return None if math.isnan(atr) else float(atr)

    def custom_stoploss(self, pair, trade, current_time, current_rate,
                        current_profit, after_fill, **kwargs):
        # Profit ladder: +5% -> breakeven, +10% -> +5%, +15% -> +10%, ...
        steps = math.floor(current_profit / 0.05)
        if steps >= 1:
            locked = (steps - 1) * 0.05
            if trade.is_short:
                stop_price = trade.open_rate * (1 - locked)
            else:
                stop_price = trade.open_rate * (1 + locked)
            return stop_price / current_rate - 1

        # Initial stop: 1 ATR from entry
        atr = self._entry_atr(pair, trade)
        if atr is None:
            return self.stoploss
        dist = atr * self.ATR_MULT
        if trade.is_short:
            stop_price = trade.open_rate + dist
        else:
            stop_price = trade.open_rate - dist
        return stop_price / current_rate - 1
