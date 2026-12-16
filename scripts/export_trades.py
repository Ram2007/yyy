import glob
import os
import sys

from freqtrade.data.btanalysis import load_backtest_data

folder = "/freqtrade/user_data/backtest_results"
files = [f for f in glob.glob(f"{folder}/backtest-result-*.json") if "meta" not in f]
if not files:
    sys.exit("No backtest results found")

latest = max(files, key=os.path.getmtime)
df = load_backtest_data(latest)
out = f"{folder}/trades.csv"
df.to_csv(out, index=False)
print(f"Wrote {len(df)} trades from {os.path.basename(latest)} to {out}")
