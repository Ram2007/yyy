import glob
import json
import os
import sys
import zipfile

import pandas as pd

folder = "/freqtrade/user_data/backtest_results"

# Freqtrade writes backtest-result-*.zip (default) or backtest-result-*.json
candidates = [
    f for f in glob.glob(f"{folder}/backtest-result-*")
    if f.endswith((".zip", ".json")) and "meta" not in os.path.basename(f)
]
if not candidates:
    sys.exit("No backtest results found in " + folder)

latest = max(candidates, key=os.path.getmtime)


def load_result(path):
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if n.endswith(".json") and "meta" not in n]
            if not names:
                sys.exit(f"No JSON inside {os.path.basename(path)}")
            with zf.open(names[0]) as fh:
                return json.load(fh)
    with open(path) as fh:
        return json.load(fh)


data = load_result(latest)

#results structure: {"strategy": {"BreakoutBot": {"trades": [...], ...}}, ...}
strategies = data.get("strategy", {})
if not strategies:
    sys.exit("Backtest file has no strategy results")

name = next(iter(strategies))
trades = strategies[name].get("trades", [])

df = pd.DataFrame(trades)
out = f"{folder}/trades.csv"
df.to_csv(out, index=False)
print(f"Wrote {len(df)} trades from {os.path.basename(latest)} to {out}")
