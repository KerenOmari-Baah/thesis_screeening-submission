"""
Financial Pre-Acquisition Screening Pipeline

This script downloads financial statement data from Yahoo Finance,
processes the data, computes financial indicators, and exports the
datasets used in the thesis results section.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path


# List of banks and their roles in the analysis
ticker_roles = {
    "JPM": "reference",
    "BAC": "reference",
    "WFC": "reference",
    "GS": "reference",
    "MS": "reference",
    "BNP.PA": "reference",
    "DBK.DE": "reference",
    "UBSG.SW": "reference",
    "BARC.L": "comparison",
    "ING.AS": "comparison",
    "ISP.MI": "comparison"
}

tickers = list(ticker_roles.keys())


# Function to keep only the most recent financial years
def keep_last_n_years(df, n=10):

    if df is None:
        return pd.DataFrame()

    if isinstance(df, pd.Series):
        df = df.to_frame()

    if df.empty:
        return df

    cols = list(df.columns)

    try:
        cols_sorted = sorted(cols)
        keep_cols = cols_sorted[-n:]
        return df[keep_cols]

    except:
        return df.iloc[:, -n:]


# Convert wide financial statement format to long format
def statement_to_long(df, ticker, role, statement_type):

    if df is None or df.empty:
        return pd.DataFrame(columns=["ticker", "role", "statement_type", "line_item", "year", "value"])

    out = df.copy()
    out.index.name = "line_item"
    out.columns = [str(c) for c in out.columns]

    long_df = out.stack().reset_index().rename(columns={"level_1": "year", 0: "value"})

    long_df["ticker"] = ticker
    long_df["role"] = role
    long_df["statement_type"] = statement_type

    return long_df[["ticker", "role", "statement_type", "line_item", "year", "value"]]


# Choose the first available column from possible financial statement labels
def pick_first_existing(df, candidates):

    for c in candidates:
        if c in df.columns:
            return df[c]

    return pd.Series([np.nan] * len(df), index=df.index)


# Convert year labels into numeric year values
def to_year(series):

    return pd.to_datetime(series, errors="coerce").dt.year


# Create folders for outputs
raw_dir = Path("data/raw")
output_dir = Path("outputs")

raw_dir.mkdir(parents=True, exist_ok=True)
output_dir.mkdir(parents=True, exist_ok=True)


# Download financial statements
income_statements = {}
balance_sheets = {}
cash_flows = {}

for ticker in tickers:

    company = yf.Ticker(ticker)

    income_statements[ticker] = company.financials
    balance_sheets[ticker] = company.balance_sheet
    cash_flows[ticker] = company.cashflow


# Convert all statements into a single long dataset
long_parts = []

for ticker in tickers:

    role = ticker_roles[ticker]

    income = keep_last_n_years(income_statements[ticker])
    balance = keep_last_n_years(balance_sheets[ticker])
    cashflow = keep_last_n_years(cash_flows[ticker])

    long_parts.append(statement_to_long(income, ticker, role, "income"))
    long_parts.append(statement_to_long(balance, ticker, role, "balance"))
    long_parts.append(statement_to_long(cashflow, ticker, role, "cashflow"))

financials_long = pd.concat(long_parts, ignore_index=True)

financials_long["value"] = pd.to_numeric(financials_long["value"], errors="coerce")

financials_long.to_csv(raw_dir / "financials_long_annual_raw.csv", index=False)


# Convert long dataset to bank-year dataset
wide = financials_long.pivot_table(
    index=["ticker", "role", "year"],
    columns=["statement_type", "line_item"],
    values="value",
    aggfunc="first"
)

wide.columns = [f"{a}__{b}" for a, b in wide.columns]

wide = wide.reset_index()

wide["year"] = to_year(wide["year"])

wide = wide.sort_values(["ticker", "year"]).reset_index(drop=True)


# Select core financial variables
wide["revenue"] = pick_first_existing(wide, [
    "income__Total Revenue",
    "income__TotalRevenue",
    "income__Operating Revenue"
])

wide["net_income"] = pick_first_existing(wide, [
    "income__Net Income",
    "income__NetIncome"
])

wide["total_assets"] = pick_first_existing(wide, [
    "balance__Total Assets",
    "balance__TotalAssets"
])

wide["equity"] = pick_first_existing(wide, [
    "balance__Total Stockholder Equity",
    "balance__Stockholders Equity"
])

wide["ocf"] = pick_first_existing(wide, [
    "cashflow__Total Cash From Operating Activities",
    "cashflow__Operating Cash Flow"
])


# Compute financial indicators
wide["net_margin"] = wide["net_income"] / wide["revenue"]

wide["cash_conversion"] = wide["ocf"] / wide["net_income"]

wide["roa"] = wide["net_income"] / wide["total_assets"]

wide["roe"] = wide["net_income"] / wide["equity"]


# Revenue growth over three years
wide["rev_lag_3"] = wide.groupby("ticker")["revenue"].shift(3)

wide["rev_cagr_3y"] = np.where(
    (wide["rev_lag_3"] > 0) & (wide["revenue"] > 0),
    (wide["revenue"] / wide["rev_lag_3"]) ** (1 / 3) - 1,
    np.nan
)


# Earnings volatility
wide["net_income_vol_5y"] = (
    wide.groupby("ticker")["net_income"]
        .rolling(5, min_periods=3)
        .std()
        .reset_index(level=0, drop=True)
)


# Save multi-year dataset
metrics_multi_year = wide[[
    "ticker", "role", "year",
    "revenue", "net_income", "total_assets", "equity", "ocf",
    "net_margin", "cash_conversion", "roa", "roe",
    "rev_cagr_3y", "net_income_vol_5y"
]]

metrics_multi_year.to_csv(output_dir / "screening_metrics_multi_year.csv", index=False)


# Select latest year for each bank
metrics_valid = metrics_multi_year.dropna(subset=["year"])

latest_index = metrics_valid.groupby("ticker")["year"].idxmax()

latest = metrics_valid.loc[latest_index].reset_index(drop=True)


# Define screening thresholds
margin_q25 = latest["net_margin"].quantile(0.25)

roa_median = latest["roa"].median()

vol_q75 = latest["net_income_vol_5y"].quantile(0.75)


# Create warning flags
latest["flag_cash_conversion"] = (latest["cash_conversion"] < 0).astype(int)

latest["flag_low_margin"] = (latest["net_margin"] < margin_q25).astype(int)

latest["flag_low_roa"] = (latest["roa"] < roa_median).astype(int)

latest["flag_high_vol"] = (latest["net_income_vol_5y"] > vol_q75).astype(int)


# Final screening score
latest["warning_score"] = (
    latest["flag_cash_conversion"] +
    latest["flag_low_margin"] +
    latest["flag_low_roa"] +
    latest["flag_high_vol"]
)


latest = latest.sort_values(["warning_score", "total_assets"], ascending=[False, False])


# Export results
latest.to_csv(output_dir / "screening_summary_latest_year.csv", index=False)

latest.to_csv(output_dir / "TABLE1_screening_summary.csv", index=False)

latest[[
    "ticker",
    "flag_cash_conversion",
    "flag_low_margin",
    "flag_low_roa",
    "flag_high_vol",
    "warning_score"
]].to_csv(output_dir / "TABLE2_warning_flags.csv", index=False)


print("Pipeline finished successfully")
print("Results saved in the outputs folder")