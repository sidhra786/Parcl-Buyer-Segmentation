"""
Buyer Segmentation and Investment Profiling - Streamlit application
Run: streamlit run app.py
Place clients.csv and properties.csv in the same folder as this file.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Parcl Buyer Intelligence", page_icon="🏢", layout="wide")
st.title("🏢 Buyer Segmentation & Investment Profiling")
st.caption("Machine-learning based real-estate market intelligence | Unified Mentor – Parcl Co. Limited")

@st.cache_data
def load_csv(path):
    return pd.read_csv(path)

def clean_and_join(clients, properties):
    clients = clients.copy()
    properties = properties.copy()
    clients["dob"] = pd.to_datetime(clients["date_of_birth"], format="mixed", errors="coerce")
    clients["age"] = ((pd.Timestamp("2024-12-31") - clients["dob"]).dt.days / 365.25)
    properties["price_num"] = pd.to_numeric(
        properties["sale_price"].astype(str).str.replace(r"[$,]", "", regex=True),
        errors="coerce"
    )
    properties["txdate"] = pd.to_datetime(properties["transaction_date"], format="mixed", errors="coerce")
    sold = properties[properties["listing_status"].astype(str).str.lower().eq("sold")].copy()
    agg = sold.groupby("client_ref").agg(
        sold_units=("listing_id", "count"),
        total_purchase_value=("price_num", "sum"),
        avg_sale_price=("price_num", "mean"),
        avg_floor_area=("floor_area_sqft", "mean"),
        office_units=("unit_category", lambda x: (x == "Office").sum()),
        apartment_units=("unit_category", lambda x: (x == "Apartment").sum())
    ).reset_index().rename(columns={"client_ref": "client_id"})
    data = clients.merge(agg, on="client_id", how="left")
    for col in ["sold_units", "total_purchase_value", "avg_sale_price",
                "avg_floor_area", "office_units", "apartment_units"]:
        data[col] = data[col].fillna(0)
    return data, properties, sold

@st.cache_data
def build_model(data):
    cat_cols = ["client_type", "gender", "country", "region",
                "acquisition_purpose", "loan_applied", "referral_channel"]
    num_cols = ["age", "satisfaction_score", "sold_units", "total_purchase_value",
                "avg_sale_price", "avg_floor_area", "office_units", "apartment_units"]
    prep = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("numeric", StandardScaler(), num_cols)
    ])
    X = prep.fit_transform(data[cat_cols + num_cols])
    model = KMeans(n_clusters=4, random_state=42, n_init=20)
    labels = model.fit_predict(X) + 1
    sil = silhouette_score(X, labels - 1) if len(set(labels)) > 1 else float("nan")

    # Elbow evaluation for candidate K values 2 to 6
    elbow_rows = []
    for k in range(2, 7):
        candidate = KMeans(n_clusters=k, random_state=42, n_init=10)
        candidate.fit(X)
        elbow_rows.append({"Clusters (k)": k, "Inertia": candidate.inertia_})
    elbow = pd.DataFrame(elbow_rows)

    # Hierarchical clustering is used as a comparison/validation view.
    dense_X = X.toarray() if hasattr(X, "toarray") else X
    hierarchical_labels = AgglomerativeClustering(
        n_clusters=4, linkage="ward"
    ).fit_predict(dense_X)
    hierarchical_sil = silhouette_score(dense_X, hierarchical_labels)

    result = data.copy()
    result["cluster"] = labels.astype(str)
    return result, sil, hierarchical_sil, elbow

base = Path(__file__).resolve().parent
clients_file = base / "clients.csv"
properties_file = base / "properties.csv"
with st.sidebar:
    st.header("Data sources")
    uploaded_clients = st.file_uploader("Upload clients CSV (optional)", type="csv", key="clients")
    uploaded_properties = st.file_uploader("Upload properties CSV (optional)", type="csv", key="properties")

try:
    c = pd.read_csv(uploaded_clients) if uploaded_clients else load_csv(str(clients_file))
    p = pd.read_csv(uploaded_properties) if uploaded_properties else load_csv(str(properties_file))
except FileNotFoundError:
    st.error("Place clients.csv and properties.csv beside app.py, or upload both files in the sidebar.")
    st.stop()
except Exception as exc:
    st.error(f"Could not read the CSV files: {exc}")
    st.stop()

required_c = {"client_id","client_type","date_of_birth","gender","country","region",
              "acquisition_purpose","satisfaction_score","loan_applied","referral_channel"}
required_p = {"listing_id","transaction_date","unit_category","floor_area_sqft",
              "sale_price","listing_status","client_ref"}
if not required_c.issubset(c.columns) or not required_p.issubset(p.columns):
    st.error("The uploaded CSV files do not contain all required project columns.")
    st.stop()

data, properties, sold = clean_and_join(c, p)
model_data, silhouette, hierarchical_silhouette, elbow_data = build_model(data)

with st.sidebar:
    st.header("Buyer filters")
    country_options = sorted(model_data["country"].dropna().astype(str).unique())
    region_options = sorted(model_data["region"].dropna().astype(str).unique())
    purpose_options = sorted(model_data["acquisition_purpose"].dropna().astype(str).unique())
    type_options = sorted(model_data["client_type"].dropna().astype(str).unique())
    countries = st.multiselect("Country", country_options, default=country_options)
    regions = st.multiselect("Region", region_options, default=region_options)
    purposes = st.multiselect("Acquisition purpose", purpose_options, default=purpose_options)
    types = st.multiselect("Client type", type_options, default=type_options)

filtered = model_data[
    model_data["country"].astype(str).isin(countries) &
    model_data["region"].astype(str).isin(regions) &
    model_data["acquisition_purpose"].astype(str).isin(purposes) &
    model_data["client_type"].astype(str).isin(types)
].copy()

if filtered.empty:
    st.warning("No clients match the selected filters. Change one or more filters.")
    st.stop()

# KPI row
k1,k2,k3,k4 = st.columns(4)
k1.metric("Clients in view", f"{len(filtered):,}")
k2.metric("Investment-purpose buyers", f"{(filtered.acquisition_purpose == 'Investment').sum():,}")
k3.metric("Loan applicants", f"{(filtered.loan_applied == 'Yes').sum():,}")
k4.metric("Average satisfaction", f"{filtered.satisfaction_score.mean():.2f} / 5")

tab1, tab2, tab3, tab4 = st.tabs([
    "Buyer Segmentation Overview", "Investor Behaviour",
    "Geographic Buyer Analysis", "Segment Insights"
])
with tab1:
    st.subheader("Buyer Segmentation Overview")
    counts = filtered["cluster"].value_counts().sort_index().rename_axis("Cluster").reset_index(name="Clients")
    col1,col2 = st.columns(2)
    with col1:
        st.plotly_chart(px.bar(counts, x="Cluster", y="Clients", title="Client distribution by K-Means cluster"), use_container_width=True)
    with col2:
        st.plotly_chart(px.pie(filtered, names="cluster", title="Cluster share", hole=.35), use_container_width=True)
    st.plotly_chart(px.line(elbow_data, x="Clusters (k)", y="Inertia", markers=True,
                            title="Elbow method: within-cluster inertia"), use_container_width=True)
    st.write(f"K-Means silhouette score (k=4): **{silhouette:.3f}**")
    st.write(f"Hierarchical clustering silhouette score (4 groups): **{hierarchical_silhouette:.3f}**")
    st.caption("A low silhouette score indicates overlapping clusters. The four-cluster K-Means labels are used for the dashboard profiles; Hierarchical clustering is included as a comparison.")

with tab2:
    st.subheader("Investor Behaviour Dashboard")
    purpose = filtered.groupby(["cluster","acquisition_purpose"]).size().reset_index(name="Clients")
    col1,col2 = st.columns(2)
    with col1:
        st.plotly_chart(px.bar(purpose, x="cluster", y="Clients", color="acquisition_purpose",
                               barmode="group", title="Acquisition purpose by cluster"), use_container_width=True)
    with col2:
        spend = filtered.groupby("cluster", as_index=False).agg(
            Average_sale_price=("avg_sale_price","mean"),
            Average_total_purchase_value=("total_purchase_value","mean"))
        st.plotly_chart(px.bar(spend, x="cluster", y="Average_sale_price",
                               title="Average linked sale price by cluster"), use_container_width=True)
    st.write("Loan behaviour")
    loan = filtered.groupby(["cluster","loan_applied"]).size().reset_index(name="Clients")
    st.plotly_chart(px.bar(loan, x="cluster", y="Clients", color="loan_applied",
                           barmode="group"), use_container_width=True)

with tab3:
    st.subheader("Geographic Buyer Analysis")
    st.caption("The supplied data provides country and region labels but no latitude/longitude. Charts are used instead of a pin map.")
    geo = filtered.groupby(["country","region"]).size().reset_index(name="Clients")
    col1,col2 = st.columns(2)
    with col1:
        country_counts = filtered["country"].value_counts().reset_index()
        country_counts.columns = ["Country","Clients"]
        st.plotly_chart(px.bar(country_counts, x="Country", y="Clients", title="Clients by country"), use_container_width=True)
    with col2:
        region_counts = filtered["region"].value_counts().head(15).reset_index()
        region_counts.columns = ["Region","Clients"]
        st.plotly_chart(px.bar(region_counts, x="Clients", y="Region", orientation="h",
                               title="Top 15 regions"), use_container_width=True)
    st.dataframe(geo.sort_values("Clients", ascending=False), use_container_width=True)

with tab4:
    st.subheader("Segment Insights Panel")
    summary = filtered.groupby("cluster").agg(
        Clients=("client_id","count"),
        Average_age=("age","mean"),
        Investment_share=("acquisition_purpose",lambda x:(x=="Investment").mean()*100),
        Loan_share=("loan_applied",lambda x:(x=="Yes").mean()*100),
        Average_satisfaction=("satisfaction_score","mean"),
        Average_sold_units=("sold_units","mean"),
        Average_sale_price=("avg_sale_price","mean"),
        Average_purchase_value=("total_purchase_value","mean")
    ).round(2).reset_index()
    st.dataframe(summary, use_container_width=True)
    st.download_button("Download filtered buyer data", filtered.to_csv(index=False).encode("utf-8"),
                       "filtered_buyer_segments.csv", "text/csv")

st.divider()
st.subheader("Property Inventory Snapshot")
status = properties["listing_status"].value_counts().reset_index()
status.columns = ["Listing status","Listings"]
st.plotly_chart(px.bar(status, x="Listing status", y="Listings"), use_container_width=True)
st.caption("Available listings have no client_ref in the supplied dataset and are not attributed to individual buyers.")
