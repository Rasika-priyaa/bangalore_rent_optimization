"""Step 4 - geo feature engineering: how much is around each locality (real OSM counts + distances)."""
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree
from .config import TECH_HUBS

R_EARTH_KM = 6371.0088


def _tree(df):
    return BallTree(np.radians(df[["lat", "lon"]].to_numpy()), metric="haversine")


def _count(pts, tree, km):
    return tree.query_radius(pts, r=km / R_EARTH_KM, count_only=True)


def _nearest(pts, tree):
    d, _ = tree.query(pts, k=1)
    return d[:, 0] * R_EARTH_KM


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH_KM * np.arcsin(np.sqrt(a))


def build_locality_features(loc: pd.DataFrame, osm: dict) -> pd.DataFrame:
    """loc: DataFrame[Locality, lat, lon] (unique). Returns it plus geo features and 0-1 component scores."""
    loc = loc.dropna(subset=["lat", "lon"]).drop_duplicates("Locality").reset_index(drop=True)
    pts = np.radians(loc[["lat", "lon"]].to_numpy())
    t = {k: _tree(v) for k, v in osm.items() if len(v)}

    def cnt(layer, km):
        return _count(pts, t[layer], km) if layer in t else np.zeros(len(loc))

    def near(layer):
        return _nearest(pts, t[layer]) if layer in t else np.full(len(loc), np.nan)

    loc["cafes_1km"] = cnt("cafe", 1)
    loc["supermarkets_1km"] = cnt("supermarket", 1)
    loc["parks_1km"] = cnt("park", 1)
    loc["bus_stops_500m"] = cnt("bus_stop", 0.5)
    loc["street_lamps_500m"] = cnt("street_lamp", 0.5)
    loc["police_2km"] = cnt("police", 2)
    loc["hospitals_2km"] = cnt("hospital", 2)
    loc["metro_km"] = near("metro")
    loc["police_km"] = near("police")
    loc["hospital_km"] = near("hospital")
    hubs = np.column_stack([haversine_km(loc["lat"], loc["lon"], la, lo) for la, lo in TECH_HUBS.values()])
    loc["hub_km"] = hubs.min(axis=1)

    pct = lambda s: s.rank(pct=True)  # noqa: E731  (percentile across localities = robust 0-1 scale)
    # Lifestyle: cafes + daily-needs shops + green space
    loc["c_lifestyle"] = (pct(loc["cafes_1km"]) + pct(loc["supermarkets_1km"]) + pct(loc["parks_1km"])) / 3
    # Transit: closeness to metro + bus stop density
    loc["c_transit"] = (pct(-loc["metro_km"].fillna(loc["metro_km"].max())) + pct(loc["bus_stops_500m"])) / 2
    # Safety PROXY (not crime data): police presence, lit streets, emergency care nearby
    loc["c_safety"] = (pct(loc["police_2km"]) + pct(-loc["police_km"].fillna(loc["police_km"].max()))
                       + pct(loc["street_lamps_500m"]) + pct(loc["hospitals_2km"])) / 4
    loc["safety_proxy"] = (loc["c_safety"] * 10).round(2)
    return loc
