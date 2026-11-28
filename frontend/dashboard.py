"""Streamlit dashboard for the Customer Behavior Prediction Platform."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ART = ROOT / "models_artifacts"
DATA = ROOT / "data" / "processed" / "customer_features.parquet"


@st.cache_data
def load_features() -> pd.DataFrame:
    if DATA.exists():
        return pd.read_parquet(DATA)
    return pd.DataFrame()


@st.cache_resource
def load_artifacts():
    best = (ART / "best_classical.txt").read_text().strip() if (ART / "best_classical.txt").exists() else "random_forest"
    model = joblib.load(ART / f"{best}.joblib")
    seg = pd.read_parquet(ART / "segment_assignments.parquet") if (ART / "segment_assignments.parquet").exists() else None
    summary = pd.read_csv(ART / "segment_summary.csv", index_col=0) if (ART / "segment_summary.csv").exists() else None
    return best, model, seg, summary


def main():
    st.set_page_config(page_title="Vantara Customer Intelligence", layout="wide")
    st.title("Vantara Customer Behavior Prediction Platform")

    df = load_features()
    best, model, seg, summary = load_artifacts()

    # Sidebar filters
    st.sidebar.header("Filters")
    if not df.empty and "country" in df.columns:
        countries = ["All"] + sorted(df["country"].unique().tolist())
        country_filter = st.sidebar.selectbox("Country", countries)
        if country_filter != "All":
            df = df[df["country"] == country_filter]

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Segments", "Churn Leaderboard", "Revenue Trends", "Customer Explanation", "Batch Scoring"]
    )

    with tab1:
        st.subheader("Customer Segments")
        if seg is not None:
            merged = df.merge(seg, on="Customer ID", how="left")
            counts = merged["segment_label"].value_counts().reset_index()
            counts.columns = ["segment", "count"]
            fig = px.pie(counts, names="segment", values="count", title="Segment Distribution")
            st.plotly_chart(fig, use_container_width=True)
            if summary is not None:
                st.dataframe(summary)
        else:
            st.info("Segment assignments not available.")

    with tab2:
        st.subheader("Churn Risk Leaderboard (High-Value, High-Risk First)")
        if not df.empty:
            from src.features.preprocess import get_unscaled_features
            try:
                X = get_unscaled_features(df, artifacts_dir=str(ART))
                art_feats = joblib.load(ART / "feature_columns.joblib")
                X = X.reindex(columns=art_feats, fill_value=0)
                proba = model.predict_proba(X)[:, 1]
                board = df[["Customer ID", "recency", "frequency", "monetary_total", "engagement_score"]].copy()
                board["churn_probability"] = proba
                board = board.sort_values(["churn_probability", "monetary_total"], ascending=[False, False])
                st.dataframe(board.head(50))
            except Exception as e:
                st.error(f"Scoring failed: {e}")

    with tab3:
        st.subheader("Revenue Trends")
        if not df.empty:
            fig = px.histogram(df, x="monetary_total", nbins=40, title="Customer Monetary Distribution")
            st.plotly_chart(fig, use_container_width=True)
            st.metric("Total Customers", len(df))
            st.metric("Avg Monetary", f"{df['monetary_total'].mean():.2f}")

    with tab4:
        st.subheader("Individual Customer Explanation")
        cid = st.text_input("Customer ID")
        if cid and not df.empty:
            try:
                row = df[df["Customer ID"].astype(str) == str(cid)]
                if row.empty:
                    st.warning("Customer not found.")
                else:
                    st.write(row.T)
                    X = get_unscaled_features(row, artifacts_dir=str(ART))
                    art_feats = joblib.load(ART / "feature_columns.joblib")
                    X = X.reindex(columns=art_feats, fill_value=0)
                    proba = model.predict_proba(X)[:, 1]
                    st.metric("Churn Probability", f"{proba[0]:.3f}")
                    # SHAP force plot image if exists
                    img = ROOT / "docs" / "shap_summary.png"
                    if img.exists():
                        st.image(str(img))
            except Exception as e:
                st.error(str(e))

    with tab5:
        st.subheader("Ad-hoc Batch Scoring (CSV Upload)")
        uploaded = st.file_uploader("Upload CSV with customer features", type=["csv"])
        if uploaded is not None:
            up = pd.read_csv(uploaded)
            st.write(up.head())
            if st.button("Score"):
                try:
                    from api.services import score_customers
                    res = score_customers(up.to_dict(orient="records"))
                    out = pd.DataFrame(res)
                    st.dataframe(out)
                    st.download_button("Download results CSV", out.to_csv(index=False), file_name="scores.csv")
                except Exception as e:
                    st.error(str(e))


if __name__ == "__main__":
    main()