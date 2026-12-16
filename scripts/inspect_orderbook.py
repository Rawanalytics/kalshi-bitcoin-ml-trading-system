"""One-shot inspection of orderbook snapshot format.

Reads a single parquet file and prints the JSON structure of yes_levels_json
and no_levels_json so we can confirm the format before writing parsers.
"""

import pandas as pd
from pathlib import Path
import json


def main():
    # Find any snapshot file
    base = Path("data/kalshi/orderbook")
    files = sorted(base.glob("*/snapshots_*.parquet"))
    if not files:
        print("No orderbook snapshot files found.")
        return

    f = files[0]
    print(f"Reading: {f}")
    df = pd.read_parquet(f)
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Time range: {df['ts'].min()} -> {df['ts'].max()}")
    print(f"Unique markets: {df['market_ticker'].nunique()}")
    print()

    row = df.iloc[0]
    print(f"=== First snapshot ===")
    print(f"ts: {row['ts']}")
    print(f"market_ticker: {row['market_ticker']}")
    print(f"sequence: {row['sequence']}")
    print()

    print(f"yes_levels_json (raw, full):")
    print(f"  {row['yes_levels_json']}")
    print()
    print(f"no_levels_json (raw, full):")
    print(f"  {row['no_levels_json']}")
    print()

    # Try to parse as JSON
    try:
        yes_parsed = json.loads(row['yes_levels_json'])
        print(f"yes_levels parsed type: {type(yes_parsed).__name__}")
        print(f"yes_levels parsed: {yes_parsed}")
    except Exception as e:
        print(f"yes_levels parse error: {e}")
    print()
    try:
        no_parsed = json.loads(row['no_levels_json'])
        print(f"no_levels parsed type: {type(no_parsed).__name__}")
        print(f"no_levels parsed: {no_parsed}")
    except Exception as e:
        print(f"no_levels parse error: {e}")


if __name__ == "__main__":
    main()
