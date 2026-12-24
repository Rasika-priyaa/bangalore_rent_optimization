"""Central configuration: paths, Bangalore bounding box, OSM layers, tech hubs."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Tests point this at a temp folder so they never touch real data.
BASE = Path(os.environ.get("RENT_DATA_DIR", ROOT))

RAW_CSV = ROOT / "data" / "raw" / "House_Rent_Dataset.csv"
EXT = BASE / "data" / "external"
PROC = BASE / "data" / "processed"
MODELS = BASE / "models"
for _p in (EXT, PROC, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

# (south, west, north, east) - Greater Bengaluru
BBOX = (12.80, 77.45, 13.20, 77.80)
USER_AGENT = "bangalore-rent-optimizer/1.0 (student portfolio project)"

# ---- OpenStreetMap layers (Overpass selectors; several selectors = union) ----
OSM_LAYERS = {
    "cafe": ['["amenity"="cafe"]'],
    "supermarket": ['["shop"~"^(supermarket|convenience)$"]'],
    "park": ['["leisure"="park"]'],
    "bus_stop": ['["highway"="bus_stop"]'],
    "metro": ['["station"="subway"]', '["railway"="station"]["subway"="yes"]'],
    "police": ['["amenity"="police"]'],
    "hospital": ['["amenity"="hospital"]'],
    "street_lamp": ['["highway"="street_lamp"]'],
}
# Bigger layers are split into n x n tiles so Overpass does not time out.
OSM_TILES = {"street_lamp": 3, "bus_stop": 3, "cafe": 2, "supermarket": 2}

# Approximate centres of the main job hubs (edit freely; the app also accepts a custom point).
TECH_HUBS = {
    "Manyata Tech Park (Hebbal)": (13.0450, 77.6206),
    "Bagmane Tech Park (CV Raman Nagar)": (12.9791, 77.6637),
    "ITPL (Whitefield)": (12.9856, 77.7360),
    "Ecospace / Outer Ring Road (Bellandur)": (12.9250, 77.6760),
    "Electronic City Phase 1": (12.8452, 77.6602),
    "Koramangala (startup hub)": (12.9352, 77.6245),
    "MG Road (CBD)": (12.9756, 77.6068),
}
