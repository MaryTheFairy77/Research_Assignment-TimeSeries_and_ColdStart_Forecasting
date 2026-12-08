"""Step 1: turn the raw M5 (Walmart) files into a small monthly panel for one store.

Output: src/data/monthly_CA_1.parquet with one row per (item, month):
    item_id, dept_id, cat_id, month, sales, age (months since launch, 1 = launch month),
    launch_month, launch_price, price_rel_dept (launch price / dept median launch price)
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
STORE = "CA_1"


def build(store: str = STORE, data_dir: Path = DATA) -> pd.DataFrame:
    out = data_dir / f"monthly_{store}.parquet"
    if out.exists():
        return pd.read_parquet(out)

    cal = pd.read_csv(data_dir / "calendar.csv", usecols=["d", "date", "wm_yr_wk"], parse_dates=["date"])
    sales = pd.read_csv(data_dir / "sales_train_evaluation.csv")
    sales = sales[sales.store_id == store]
    long = sales.melt(id_vars=["item_id", "dept_id", "cat_id"], value_vars=[c for c in sales if c.startswith("d_")],
                      var_name="d", value_name="sales").merge(cal[["d", "date"]], on="d")
    long["month"] = long.date.dt.to_period("M")

    # keep only complete calendar months (data runs 29 Jan 2011 - 22 May 2016)
    full = long.groupby("month").date.nunique()
    full_months = full[full == full.index.days_in_month].index
    monthly = (long[long.month.isin(full_months)]
               .groupby(["item_id", "dept_id", "cat_id", "month"], as_index=False).sales.sum())

    # launch = first week the item has a shelf price in this store
    prices = pd.read_csv(data_dir / "sell_prices.csv")
    prices = prices[prices.store_id == store]
    first_wk = prices.sort_values("wm_yr_wk").groupby("item_id").first().reset_index()
    wk_start = cal.groupby("wm_yr_wk").date.min()
    first_wk["launch_month"] = first_wk.wm_yr_wk.map(wk_start).dt.to_period("M")
    first_wk = first_wk.rename(columns={"sell_price": "launch_price"})[["item_id", "launch_month", "launch_price"]]

    monthly = monthly.merge(first_wk, on="item_id")
    monthly = monthly[monthly.month >= monthly.launch_month]  # drop pre-launch zeros (not real demand)
    monthly["age"] = (monthly.month - monthly.launch_month).apply(lambda x: x.n) + 1
    dept_med = first_wk.merge(monthly[["item_id", "dept_id"]].drop_duplicates()).groupby("dept_id").launch_price.median()
    monthly["price_rel_dept"] = monthly.launch_price / monthly.dept_id.map(dept_med)
    monthly["month"] = monthly.month.dt.to_timestamp()
    monthly["launch_month"] = monthly.launch_month.dt.to_timestamp()
    monthly = monthly.sort_values(["item_id", "month"]).reset_index(drop=True)
    monthly.to_parquet(out)
    return monthly


if __name__ == "__main__":
    df = build()
    print(df.head())
    print("items:", df.item_id.nunique(), "months:", df.month.min().date(), "->", df.month.max().date())
    print("share of zero months:", round((df.sales == 0).mean(), 3))
