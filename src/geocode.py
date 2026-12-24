"""Step 2 - turn locality names into real coordinates with OpenStreetMap Nominatim (cached)."""
import time
import numpy as np
import pandas as pd
import requests
from .config import BBOX, EXT, USER_AGENT

URL = "https://nominatim.openstreetmap.org/search"
CACHE = EXT / "geocode_cache.csv"


def _variants(loc: str):
    parts = [p.strip() for p in loc.split(",") if p.strip()]
    seen = []
    for cand in [loc] + parts[:1] + parts[-1:]:
        if cand and cand not in seen:
            seen.append(cand)
    return seen


def _lookup(q: str):
    s, w, n, e = BBOX
    params = {"q": f"{q}, Bengaluru, Karnataka, India", "format": "json", "limit": 1,
              "viewbox": f"{w},{n},{e},{s}", "bounded": 1, "countrycodes": "in"}
    for attempt in range(3):
        try:
            r = requests.get(URL, params=params, headers={"User-Agent": USER_AGENT}, timeout=30)
            if r.status_code == 200:
                js = r.json()
                return (float(js[0]["lat"]), float(js[0]["lon"])) if js else None
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return None


def geocode_localities(localities, offline=False):
    """Returns DataFrame[Locality, lat, lon]; unresolved localities have NaN (and are cached)."""
    cache = pd.read_csv(CACHE) if CACHE.exists() else pd.DataFrame(columns=["Locality", "lat", "lon", "query"])
    done = set(cache["Locality"])
    todo = [l for l in sorted(set(localities)) if l not in done]
    if todo and offline:
        raise RuntimeError(f"{len(todo)} localities not in geocode cache and --offline is set")
    rows = []
    for i, loc in enumerate(todo, 1):
        hit, used = None, None
        for q in _variants(loc):
            hit = _lookup(q)
            time.sleep(1.1)  # Nominatim usage policy: max 1 request / second
            if hit:
                used = q
                break
        rows.append({"Locality": loc, "lat": hit[0] if hit else np.nan,
                     "lon": hit[1] if hit else np.nan, "query": used})
        print(f"  geocode {i}/{len(todo)}: {loc} -> {hit}")
        if i % 20 == 0:
            pd.concat([cache, pd.DataFrame(rows)]).to_csv(CACHE, index=False)
    if rows:
        cache = pd.concat([cache, pd.DataFrame(rows)], ignore_index=True)
        cache.to_csv(CACHE, index=False)
    return cache[cache["Locality"].isin(set(localities))][["Locality", "lat", "lon"]]
