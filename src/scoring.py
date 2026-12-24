"""Livability / Value score: transparent weighted blend of 0-1 components (replaces the old 'divide by rent')."""
import numpy as np
import pandas as pd
from .features import haversine_km

COMPONENTS = {  # label -> column holding a 0-1 'higher is better' value
    "Affordability": "c_afford",
    "Deal quality (ML)": "c_deal",
    "Lifestyle (cafes, shops, parks)": "c_lifestyle",
    "Transit (metro, buses)": "c_transit",
    "Safety proxy": "c_safety",
    "Short commute": "c_commute",
}


def add_listing_components(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["c_afford"] = 1 - df.groupby("BHK")["Rent"].rank(pct=True)           # cheap *for its BHK size*
    df["c_deal"] = (-np.log(df["price_ratio"])).rank(pct=True)              # cheaper than ML fair rent
    return df


def add_commute(df: pd.DataFrame, office_lat: float, office_lon: float) -> pd.DataFrame:
    df = df.copy()
    df["office_km"] = (haversine_km(df["lat"], df["lon"], office_lat, office_lon) * 1.3).round(1)  # ~road km
    df["c_commute"] = 1 - df["office_km"].rank(pct=True)
    return df


def final_score(df: pd.DataFrame, weights: dict) -> pd.DataFrame:
    """weights: {component label: 0..10}. Score is 0-100."""
    df = df.copy()
    tot = sum(weights.values()) or 1
    df["score"] = sum(df[COMPONENTS[k]] * w for k, w in weights.items()) / tot * 100
    return df.round({"score": 1})


def neighbourhood_table(df: pd.DataFrame, min_listings=3) -> pd.DataFrame:
    g = df.groupby("Neighbourhood").agg(
        listings=("Rent", "size"), median_rent=("Rent", "median"), rent_per_sqft=("rent_per_sqft", "median"),
        score=("score", "mean"), good_deals=("deal", lambda s: (s == "Good deal").mean() * 100),
        lat=("lat", "mean"), lon=("lon", "mean"),
        **{k: (v, "mean") for k, v in COMPONENTS.items()}).reset_index()
    g = g[g["listings"] >= min_listings].copy()
    if len(g):
        g["hidden_gem"] = (g["score"] >= g["score"].quantile(.75)) & (g["rent_per_sqft"] <= g["rent_per_sqft"].median())
    return g.sort_values("score", ascending=False).round(2)
