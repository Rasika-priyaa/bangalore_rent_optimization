"""Bangalore Rent Optimizer - Streamlit dashboard (data analytics + machine learning)."""
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.config import MODELS, PROC, EXT, TECH_HUBS
from src.scoring import COMPONENTS, add_commute, final_score, neighbourhood_table

st.set_page_config(page_title="Bangalore Rent Optimizer", page_icon="🏙️", layout="wide")


@st.cache_data
def load():
    return (pd.read_csv(PROC / "listings_scored.csv"), pd.read_csv(PROC / "localities.csv"),
            json.loads((MODELS / "model_report.json").read_text()),
            json.loads((PROC / "pipeline_meta.json").read_text()))


@st.cache_resource
def load_model():
    return joblib.load(MODELS / "rent_model.joblib")


def show_map(d, color, hover):
    d = d.copy()
    rng = np.random.default_rng(0)  # tiny display-only jitter so listings in one locality don't overlap
    d["lat_j"] = d["lat"] + rng.normal(0, 0.0012, len(d))
    d["lon_j"] = d["lon"] + rng.normal(0, 0.0012, len(d))
    fn = px.scatter_map if hasattr(px, "scatter_map") else px.scatter_mapbox
    style = {"map_style": "open-street-map"} if hasattr(px, "scatter_map") else {"mapbox_style": "open-street-map"}
    centre = {"lat": float(d["lat"].mean()), "lon": float(d["lon"].mean())}  # set explicitly: newer Plotly no longer auto-centres
    fig = fn(d, lat="lat_j", lon="lon_j", color=color, hover_name="Locality", hover_data=hover, zoom=10.2,
             center=centre, height=520, color_continuous_scale="Turbo", **style)
    fig.update_traces(marker={"size": 9})
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, width="stretch")


try:
    df, loc, report, meta = load()
except FileNotFoundError:
    st.title("🏙️ Bangalore Rent Optimizer")
    st.error("Data not built yet. Run the pipeline once (needs internet), then refresh:")
    st.code("python run_pipeline.py")
    st.stop()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Your search")
    budget = st.slider("Max monthly rent (₹)", 5_000, 150_000, 35_000, 1_000)
    bhk = st.multiselect("BHK", sorted(df["BHK"].unique()), default=[1, 2])
    furn = st.multiselect("Furnishing", sorted(df["Furnishing Status"].unique()), default=list(df["Furnishing Status"].unique()))
    tenant = st.selectbox("Tenant type", ["Any", "Bachelors", "Family"])
    min_size = st.number_input("Min size (sq ft)", 0, 3000, 300, 50)
    st.subheader("Office / college location")
    hub = st.selectbox("Pick a hub", list(TECH_HUBS) + ["Custom point"])
    olat, olon = TECH_HUBS.get(hub, (12.9716, 77.5946))
    if hub == "Custom point":
        olat = st.number_input("Latitude", 12.80, 13.20, olat, format="%.4f")
        olon = st.number_input("Longitude", 77.45, 77.80, olon, format="%.4f")
    st.subheader("What matters to you? (0-10)")
    w = {k: st.slider(k, 0, 10, d) for k, d in zip(COMPONENTS, [8, 6, 4, 5, 5, 6])}

work = add_commute(df, olat, olon)
work = final_score(work, w)
f = work[(work["Rent"] <= budget) & (work["Size"] >= min_size) & work["Furnishing Status"].isin(furn)]
if bhk:
    f = f[f["BHK"].isin(bhk)]
if tenant != "Any":
    f = f[f["Tenant Preferred"].isin([tenant, "Bachelors/Family"])]

st.title("🏙️ Bangalore Rent Optimizer")
st.caption("Real rent listings + real OpenStreetMap data + ML fair-rent model. Find where your money goes furthest.")
t1, t2, t3, t4, t5, t6 = st.tabs(["🏠 Find my home", "🏘️ Neighbourhoods", "📊 Market insights",
                                  "🤖 Rent predictor", "🧪 Model report", "ℹ️ Methodology"])

# ------------------------------------------------------------------ tab 1
with t1:
    if f.empty:
        st.warning("No listings match these filters - raise the budget or relax the filters.")
    else:
        nb = neighbourhood_table(f, 2)
        c = st.columns(4)
        c[0].metric("Matching listings", len(f))
        c[1].metric("Best neighbourhood", nb.iloc[0]["Neighbourhood"] if len(nb) else "-")
        c[2].metric("Median rent", f"₹{f['Rent'].median():,.0f}")
        c[3].metric("Good deals found", int((f["deal"] == "Good deal").sum()))
        show_map(f, "score", {"Rent": True, "BHK": True, "deal": True, "score": True, "lat_j": False, "lon_j": False})
        st.subheader("Top listings for you")
        cols = ["Locality", "BHK", "Size", "Furnishing Status", "Rent", "fair_rent", "deal", "score",
                "metro_km", "office_km", "cafes_1km", "safety_proxy"]
        top = f.sort_values("score", ascending=False)[cols].head(50).rename(columns={
            "fair_rent": "ML fair rent", "metro_km": "Metro km", "office_km": "Office km (road est.)",
            "cafes_1km": "Cafes in 1km", "safety_proxy": "Safety proxy /10"})
        st.dataframe(top.round(1), width="stretch", hide_index=True)
        st.download_button("Download results (CSV)", top.to_csv(index=False), "my_shortlist.csv")

# ------------------------------------------------------------------ tab 2
with t2:
    min_n = st.slider("Minimum listings per neighbourhood", 2, 15, 4)
    nb = neighbourhood_table(f, min_n)
    if nb.empty:
        st.info("Not enough listings - lower the minimum or relax filters.")
    else:
        a, b = st.columns(2)
        top15 = nb.head(15).iloc[::-1]
        a.plotly_chart(px.bar(top15, x="score", y="Neighbourhood", orientation="h", title="Top neighbourhoods by your score",
                              color="median_rent", color_continuous_scale="Tealgrn_r"), width="stretch")
        fig = px.scatter(nb, x="rent_per_sqft", y="score", size="listings", color="hidden_gem",
                         hover_name="Neighbourhood", title="Hidden gems = high score, below-median rent/sq ft",
                         color_discrete_map={True: "#E4572E", False: "#9aa5b1"})
        fig.add_vline(x=nb["rent_per_sqft"].median(), line_dash="dot")
        fig.add_hline(y=nb["score"].quantile(.75), line_dash="dot")
        b.plotly_chart(fig, width="stretch")
        gems = nb[nb["hidden_gem"]]["Neighbourhood"].tolist()
        st.success("💎 Hidden gems for your priorities: " + (", ".join(gems[:12]) or "none at these settings"))
        st.subheader("Compare neighbourhoods")
        pick = st.multiselect("Choose up to 3", nb["Neighbourhood"].tolist(), default=nb["Neighbourhood"].head(2).tolist(), max_selections=3)
        radar = go.Figure()
        for n in pick:
            r = nb[nb["Neighbourhood"] == n].iloc[0]
            radar.add_trace(go.Scatterpolar(r=[r[k] for k in COMPONENTS], theta=list(COMPONENTS), fill="toself", name=n))
        radar.update_layout(polar=dict(radialaxis=dict(range=[0, 1])), height=420)
        st.plotly_chart(radar, width="stretch")
        st.dataframe(nb.drop(columns=["lat", "lon"]), width="stretch", hide_index=True)

# ------------------------------------------------------------------ tab 3
with t3:
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(df, x="Rent", nbins=50, log_y=False, title="Rent distribution (₹/month)"), width="stretch")
    b.plotly_chart(px.box(df, x="BHK", y="rent_per_sqft", title="Rent per sq ft by BHK"), width="stretch")
    a, b = st.columns(2)
    nbh = df.groupby("Neighbourhood").agg(n=("Rent", "size"), rps=("rent_per_sqft", "median")).query("n >= 8").sort_values("rps")
    a.plotly_chart(px.bar(nbh.tail(12).reset_index(), x="rps", y="Neighbourhood", orientation="h", title="Priciest areas (₹/sq ft)"), width="stretch")
    b.plotly_chart(px.bar(nbh.head(12).reset_index(), x="rps", y="Neighbourhood", orientation="h", title="Cheapest areas (₹/sq ft)"), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(px.box(df, x="Furnishing Status", y="Rent", log_y=True, title="Furnishing effect on rent"), width="stretch")
    num = ["Rent", "Size", "BHK", "Bathroom", "metro_km", "cafes_1km", "safety_proxy", "hub_km", "bus_stops_500m"]
    b.plotly_chart(px.imshow(df[num].corr(method="spearman").round(2), text_auto=True, color_continuous_scale="RdBu_r",
                             zmin=-1, zmax=1, title="Spearman correlation"), width="stretch")

# ------------------------------------------------------------------ tab 4
with t4:
    st.subheader("Is this rent fair?")
    mdl = load_model()
    a, b, c = st.columns(3)
    place = a.selectbox("Locality", sorted(loc["Locality"]))
    k = a.selectbox("BHK", [1, 2, 3, 4], 1)
    size = b.number_input("Size (sq ft)", 200, 5000, 900, 50)
    bath = b.number_input("Bathrooms", 1, 6, 2)
    furn_in = c.selectbox("Furnishing", sorted(df["Furnishing Status"].unique()), 1)
    atype = c.selectbox("Area type", sorted(df["Area Type"].unique()))
    tp = a.selectbox("Tenant preferred", sorted(df["Tenant Preferred"].unique()), 0)
    fl = b.number_input("Floor", 0, 60, 2)
    tf = c.number_input("Total floors", 1, 60, 5)
    quoted = st.number_input("Rent quoted by the owner (₹, optional)", 0, 500000, 0, 500)
    row = loc[loc["Locality"] == place].iloc[0].to_dict()
    row.update({"BHK": k, "Size": size, "Bathroom": bath, "floor_no": fl, "total_floors": tf,
                "floor_ratio": fl / tf, "Furnishing Status": furn_in, "Area Type": atype, "Tenant Preferred": tp})
    X = pd.DataFrame([row])[mdl["num"] + mdl["cat"]]
    pred = float(np.expm1(mdl["model"].predict(X))[0])
    lo, hi = pred * np.exp(mdl["interval_log"][0]), pred * np.exp(mdl["interval_log"][1])
    st.metric("Estimated fair rent", f"₹{pred:,.0f} / month", f"typical range ₹{lo:,.0f} - ₹{hi:,.0f}", delta_color="off")
    if quoted:
        r = quoted / pred
        verdict = "🟢 Good deal" if r < .85 else "🔴 Overpriced - negotiate" if r > 1.15 else "🟡 Fair price"
        st.markdown(f"### {verdict}  ({(r - 1) * 100:+.0f}% vs fair rent)")

# ------------------------------------------------------------------ tab 5
with t5:
    st.subheader(f"Best model: {report['best_model']}")
    st.dataframe(pd.DataFrame(report["comparison"]), width="stretch", hide_index=True)
    om = report["oof_metrics"]
    c = st.columns(4)
    c[0].metric("R² (cross-validated)", om["R2"])
    c[1].metric("Typical error (median)", f"₹{om['MedianAE']:,.0f}")
    c[2].metric("MAPE", f"{om['MAPE_%']:.1f}%")
    c[3].metric("Predictions within ±20%", f"{om['Within20%']:.0f}%")
    a, b = st.columns(2)
    imp = pd.DataFrame(report["importance"]).iloc[::-1]
    a.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h", title="What drives rent? (permutation importance)"), width="stretch")
    mx = float(df["Rent"].quantile(.99))
    sc = px.scatter(df[df["Rent"] < mx], x="Rent", y="fair_rent", color="deal", opacity=.6, title="Actual vs predicted (out-of-fold)",
                    color_discrete_map={"Good deal": "#2a9d8f", "Fair": "#bbb", "Overpriced": "#E4572E"})
    sc.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(dash="dot", color="black"), name="perfect"))
    b.plotly_chart(sc, width="stretch")

# ------------------------------------------------------------------ tab 6
with t6:
    osm_meta = json.loads((EXT / "osm_meta.json").read_text()) if (EXT / "osm_meta.json").exists() else {}
    when = next(iter(osm_meta.values()), {}).get("fetched_at", "unknown")
    st.markdown(f"""
**Data sources**
- **Rent listings:** Kaggle *House Rent Prediction* dataset - {meta['cleaning']['kept_after_dedup']} cleaned Bangalore listings (posted Apr-Jul 2022, so absolute rents are older; relative comparisons still hold).
- **Coordinates:** OpenStreetMap Nominatim geocoding of each locality ({meta['cleaning']['geocoded_listings']} listings located).
- **Cafes, supermarkets, parks, bus stops, metro stations, police stations, hospitals, street lamps:** OpenStreetMap via Overpass API (fetched {when}). Counts: {meta['osm_counts']}.

**How scores work** - each factor becomes a 0-1 percentile, then a weighted average using *your* sliders: {", ".join(COMPONENTS)}.
`Deal quality` comes from the ML model: listing rent vs predicted fair rent (out-of-fold, so no listing judges itself).

**Honest limitations**
- *Safety is a proxy* (police stations, street lamps, hospitals nearby) - not crime statistics.
- OSM coverage varies by area; sparse tagging can under-count cafes or lamps.
- Locality coordinates are area centres, not exact addresses. Commute = straight-line x 1.3, not live traffic.
- Listings are from 2022; use fair-rent estimates as a negotiation guide, not a quote.
""")