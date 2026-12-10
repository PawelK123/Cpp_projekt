from pathlib import Path
import re
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "wynik"
OUT_DIR.mkdir(exist_ok=True)

TRAIN_SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25"]
TEST_SEASONS = ["2025-26", "2026-27"]

tabela_files = sorted(BASE_DIR.glob("tabela*.csv"))
merged_by_season = {}

for tabela_path in tabela_files:
    match = re.search(r"tabela(.+)\.csv$", tabela_path.name)
    if not match:
        continue

    season = match.group(1)
    pos_path = BASE_DIR / f"posession{season}.csv"
    xg_path = BASE_DIR / f"xg{season}.csv"

    if not pos_path.exists() or not xg_path.exists():
        print(f"Pominięto {season}: brakuje pliku posession lub xg.")
        continue

    df_tabela = pd.read_csv(tabela_path)
    df_tabela.columns = df_tabela.columns.str.strip()

    df_pos = pd.read_csv(pos_path)
    df_pos.columns = df_pos.columns.str.strip()

    df_xg = pd.read_csv(xg_path)
    df_xg.columns = df_xg.columns.str.strip()

    df_tabela = df_tabela[["Squad", "GF", "GA", "Pts"]].copy()

    for df in (df_tabela, df_pos, df_xg):
        df["Squad"] = df["Squad"].astype(str).str.strip()

    df_merged = df_tabela.merge(df_pos, on="Squad", how="left").merge(
        df_xg, on="Squad", how="left"
    )

    df_merged.insert(0, "Season", season)

    out_file = OUT_DIR / f"tabela_polaczona_{season}.csv"
    df_merged.to_csv(out_file, index=False)
    merged_by_season[season] = df_merged
    print(f"Zapisano: {out_file}")

# 1. Połączenie sezonów 2021/22 - 2024/25 jeden pod drugim
train_dfs = [merged_by_season[s] for s in TRAIN_SEASONS if s in merged_by_season]
train_df = pd.concat(train_dfs, ignore_index=True)

# 2. Zastąpienie zer (0) medianą z danej kolumny (dla kolumn liczbowych)
train_medians = {}
numeric_cols = train_df.select_dtypes(include="number").columns
for col in numeric_cols:
    median_val = train_df[col].replace(0, np.nan).median()
    train_medians[col] = median_val
    train_df[col] = train_df[col].replace(0, median_val)

train_out_path = OUT_DIR / "train_dataset.csv"
train_df.to_csv(train_out_path, index=False)
print(f"Zapisano zbiór treningowy: {train_out_path} (wiersze: {len(train_df)})")

# 3. Zbiór testowy (2025/26 - 2026/27)
test_dfs = [merged_by_season[s] for s in TEST_SEASONS if s in merged_by_season]
test_df = pd.concat(test_dfs, ignore_index=True)

for col, median_val in train_medians.items():
    if col in test_df.columns:
        test_df[col] = test_df[col].replace(0, median_val)

test_out_path = OUT_DIR / "test_dataset.csv"
test_df.to_csv(test_out_path, index=False)
print(f"Zapisano zbiór testowy: {test_out_path} (wiersze: {len(test_df)})")