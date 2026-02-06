"""
scripts/feature_engineering.py
输入 CSV: date, sku, units_sold, price, inventory, promo_flag (date 格式 YYYY-MM-DD)
输出: processed dataframe 包含滞后与滚动特征
"""
import pandas as pd
import numpy as np

LAGS = [1,7,14,28]
ROLL_WINDOWS = [7,14,28]

def create_time_features(df, date_col='date'):
    df[date_col] = pd.to_datetime(df[date_col])
    df['day_of_week'] = df[date_col].dt.weekday
    df['day_of_month'] = df[date_col].dt.day
    df['week_of_year'] = df[date_col].dt.isocalendar().week.astype(int)
    df['month'] = df[date_col].dt.month
    df['is_weekend'] = df['day_of_week'].isin([5,6]).astype(int)
    return df

def create_lag_roll_features(df, group_col='sku', target_col='units_sold'):
    df = df.sort_values([group_col, 'date']).copy()
    for lag in LAGS:
        df[f'lag_{lag}'] = df.groupby(group_col)[target_col].shift(lag)
    for w in ROLL_WINDOWS:
        df[f'roll_mean_{w}'] = df.groupby(group_col)[target_col].shift(1).rolling(window=w).mean().reset_index(level=0, drop=True)
        df[f'roll_std_{w}'] = df.groupby(group_col)[target_col].shift(1).rolling(window=w).std().reset_index(level=0, drop=True)
    # fill NaN with -1 for categorical model or with 0 for numeric
    df.fillna(-1, inplace=True)
    return df

def prepare(df):
    df = create_time_features(df)
    df = create_lag_roll_features(df)
    return df

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python3 scripts/feature_engineering.py input.csv output.csv")
        sys.exit(1)
    in_csv = sys.argv[1]
    out_csv = sys.argv[2]
    df = pd.read_csv(in_csv)
    proc = prepare(df)
    proc.to_csv(out_csv, index=False)
    print("Wrote", out_csv)