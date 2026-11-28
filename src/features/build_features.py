"""Customer-level feature engineering with point-in-time cutoff discipline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _cfg():
    return load_config()


def determine_cutoff(df: pd.DataFrame, date_col: str, horizon_days: int) -> pd.Timestamp:
    """Cutoff = max date - horizon, so a full prediction window exists."""
    max_date = pd.to_datetime(df[date_col]).max()
    return max_date - pd.Timedelta(days=horizon_days)


def build_customer_features(
    df: pd.DataFrame,
    cutoff: pd.Timestamp | None = None,
    horizon_days: int = 90,
    customer_col: str = "Customer ID",
    date_col: str = "InvoiceDate",
    invoice_col: str = "Invoice",
    stock_col: str = "StockCode",
    qty_col: str = "Quantity",
    price_col: str = "Price",
    country_col: str = "Country",
) -> pd.DataFrame:
    """Build customer-level feature table.

    Features use only transactions with ``date <= cutoff`` (strictly, the
    observation window). Targets (churn, future revenue) use transactions in
    ``(cutoff, cutoff + horizon]``. This enforces point-in-time discipline.
    """
    cfg = _cfg()
    if cutoff is None:
        cutoff = determine_cutoff(df, date_col, horizon_days)
    cutoff = pd.Timestamp(cutoff)
    future_end = cutoff + pd.Timedelta(days=horizon_days)

    obs = df[pd.to_datetime(df[date_col]) <= cutoff].copy()
    fut = df[(pd.to_datetime(df[date_col]) > cutoff) &
             (pd.to_datetime(df[date_col]) <= future_end)].copy()

    logger.info("Cutoff=%s future_end=%s obs_rows=%d fut_rows=%d", cutoff, future_end, len(obs), len(fut))

    # revenue per line
    obs["revenue"] = obs[qty_col].clip(lower=0) * obs[price_col]  # returns handled separately
    # Actually use signed quantity for returns impact? Use quantity*price for returns (negative)
    obs["revenue"] = obs[qty_col] * obs[price_col]

    g = obs.groupby(customer_col)

    # Recency
    last_purchase = g[date_col].max()
    recency = (cutoff - last_purchase).dt.days

    # Frequency: distinct orders
    frequency = g[invoice_col].nunique()

    # Monetary
    monetary_total = g["revenue"].sum()
    monetary_avg_order = monetary_total / frequency.replace(0, np.nan)

    # Total items
    total_qty = g[qty_col].sum()
    n_lines = g.size()
    avg_basket_size = total_qty / frequency.replace(0, np.nan)

    # Distinct products
    n_products = g[stock_col].nunique()

    # Return rate
    returns = obs[obs[qty_col] < 0].groupby(customer_col).size()
    return_rate = (returns / n_lines).fillna(0.0)

    # Time between purchases variance
    def gap_variance(dates: pd.Series) -> float:
        ds = pd.to_datetime(dates).sort_values().unique()
        if len(ds) < 2:
            return 0.0
        gaps = np.diff(ds).astype("timedelta64[D]").astype(float)
        return float(np.var(gaps)) if len(gaps) > 0 else 0.0

    gap_var = g[date_col].agg(gap_variance)

    # Purchase frequency trend (slope of monthly order counts)
    def freq_trend(sub: pd.DataFrame) -> float:
        sub = sub.copy()
        sub["_month"] = pd.to_datetime(sub[date_col]).dt.to_period("M")
        monthly = sub.groupby("_month")[invoice_col].nunique()
        if len(monthly) < 2:
            return 0.0
        x = np.arange(len(monthly))
        y = monthly.values.astype(float)
        try:
            slope, *_ = stats.linregress(x, y)
            return float(slope)
        except Exception:
            return 0.0

    trend = obs.groupby(customer_col).apply(freq_trend)

    # Seasonal concentration: max monthly share of orders
    def seasonal_conc(sub: pd.DataFrame) -> float:
        sub = sub.copy()
        sub["_month"] = pd.to_datetime(sub[date_col]).dt.month
        counts = sub.groupby("_month")[invoice_col].nunique()
        if counts.sum() == 0:
            return 0.0
        return float(counts.max() / counts.sum())

    season_conc = obs.groupby(customer_col).apply(seasonal_conc)

    # Discount sensitivity proxy: coefficient of variation of unit price
    def price_cv(prices: pd.Series) -> float:
        m = prices.mean()
        if m == 0 or pd.isna(m):
            return 0.0
        sd = prices.std(ddof=0)
        if pd.isna(sd):
            return 0.0
        return float(sd / (abs(m) + 1e-9))

    discount_sens = g[price_col].agg(price_cv)

    # Top product share (affinity)
    def top_product_share(sub: pd.DataFrame) -> float:
        vc = sub.groupby(stock_col)["revenue"].sum()
        total = vc.sum()
        if total == 0:
            return 0.0
        return float(vc.max() / total)

    top_prod_share = obs.groupby(customer_col).apply(top_product_share)

    # Country (most common)
    country = g[country_col].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0])

    # Lifetime span
    first_purchase = g[date_col].min()
    lifetime_days = (cutoff - first_purchase).dt.days

    # Assemble
    features = pd.DataFrame({
        "recency": recency,
        "frequency": frequency,
        "monetary_total": monetary_total,
        "monetary_avg_order": monetary_avg_order,
        "total_qty": total_qty,
        "n_lines": n_lines,
        "avg_basket_size": avg_basket_size,
        "n_products": n_products,
        "return_rate": return_rate,
        "gap_variance": gap_var,
        "freq_trend": trend,
        "seasonal_conc": season_conc,
        "discount_sensitivity": discount_sens,
        "top_product_share": top_prod_share,
        "country": country,
        "lifetime_days": lifetime_days,
    })

    # Engagement score composite
    def _minmax(s: pd.Series) -> pd.Series:
        mn, mx = s.min(), s.max()
        if mx - mn == 0:
            return pd.Series(0.5, index=s.index)
        return (s - mn) / (mx - mn)

    rec_n = _minmax(features["recency"])  # higher recency = worse, invert
    freq_n = _minmax(features["frequency"])
    mon_n = _minmax(features["monetary_total"])
    features["engagement_score"] = (freq_n + mon_n + (1 - rec_n)) / 3.0

    # Targets
    # churn label: no purchase in future window
    future_customers = set(fut[customer_col].unique())
    features["churn"] = [0 if c in future_customers else 1 for c in features.index]

    # future revenue (CLV target)
    fut["revenue"] = fut[qty_col] * fut[price_col]
    future_rev = fut.groupby(customer_col)["revenue"].sum()
    features["future_revenue"] = features.index.map(lambda c: float(future_rev.get(c, 0.0)))
    features["future_revenue"] = features["future_revenue"].clip(lower=0.0)

    features.index.name = customer_col
    features = features.reset_index()

    # one-hot country later in pipeline; keep raw for now
    logger.info("Built features for %d customers; churn rate=%.3f", len(features), features["churn"].mean())
    return features