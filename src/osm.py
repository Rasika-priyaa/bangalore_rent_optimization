
"""Step 3 - download real points of interest (cafes, metro, police, ...) from OpenStreetMap Overpass.

Robust version: shows the real error, tries several free servers, saves every small tile so a
re-run resumes where it stopped.   Quick connection test:  python -m src.osm
"""
import json
import time
from datetime import datetime, timezone
import pandas as pd
import requests
from .config import BBOX, EXT, OSM_LAYERS, USER_AGENT

MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
# n x n small tiles per layer: more tiles = smaller, friendlier requests
TILES = {"cafe": 3, "supermarket": 3, "park": 2, "bus_stop": 4, "metro": 1,
         "police": 2, "hospital": 2, "street_lamp": 4}
META = EXT / "osm_meta.json"
TILE_DIR = EXT / "tiles"
TILE_DIR.mkdir(parents=True, exist_ok=True)


def _tiles(bbox, n):
    s, w, nn, e = bbox
    ds, dw = (nn - s) / n, (e - w) / n
    return [(s + i * ds, w + j * dw, s + (i + 1) * ds, w + (j + 1) * dw) for i in range(n) for j in range(n)]


def _query(selectors, bbox):
    s, w, n, e = bbox
    body = "".join(f"nwr{sel}({s:.5f},{w:.5f},{n:.5f},{e:.5f});" for sel in selectors)
    return f"[out:json][timeout:90];({body});out center qt;"


def _run(q, tries=5):
    for attempt in range(1, tries + 1):
        for url in MIRRORS:
            host = url.split("/")[2]
            try:
                r = requests.post(url, data={"data": q}, headers={"User-Agent": USER_AGENT}, timeout=150)
            except requests.RequestException as ex:
                print(f"    {host}: network error -> {type(ex).__name__}: {str(ex)[:90]}")
                continue
            if r.status_code != 200:
                print(f"    {host}: HTTP {r.status_code} {r.text[:80].strip()!r}")
                continue
            try:
                js = r.json()
            except ValueError:
                print(f"    {host}: reply was not JSON: {r.text[:80]!r}")
                continue
            if "runtime error" in str(js.get("remark", "")):
                print(f"    {host}: server overloaded -> {js['remark'][:80]}")
                continue
            return js["elements"]
        wait = 15 * attempt
        print(f"    all servers failed (round {attempt}/{tries}); waiting {wait}s ...")
        time.sleep(wait)
    raise RuntimeError("Overpass failed after retries. Wait a few minutes and run again - finished tiles are saved.")


def fetch_layer(name):
    n = TILES.get(name, 1)
    parts = []
    for i, tile in enumerate(_tiles(BBOX, n)):
        f = TILE_DIR / f"{name}_{n}_{i}.csv"
        if f.exists():
            parts.append(pd.read_csv(f))
            continue
        rows = {}
        for el in _run(_query(OSM_LAYERS[name], tile)):
            lat = el.get("lat") or el.get("center", {}).get("lat")
            lon = el.get("lon") or el.get("center", {}).get("lon")
            if lat is not None and lon is not None:
                rows[(el["type"], el["id"])] = {"lat": lat, "lon": lon, "name": el.get("tags", {}).get("name")}
        part = pd.DataFrame(list(rows.values()), columns=["lat", "lon", "name"])
        part.to_csv(f, index=False)
        parts.append(part)
        print(f"    tile {i + 1}/{n * n}: {len(part)} points")
        time.sleep(4)  # be polite to the free server
    return pd.concat(parts, ignore_index=True).drop_duplicates(["lat", "lon"])


def load_osm(refresh=False, offline=False):
    meta = json.loads(META.read_text()) if META.exists() else {}
    out = {}
    for name in OSM_LAYERS:
        f = EXT / f"osm_{name}.csv"
        if f.exists() and not refresh:
            out[name] = pd.read_csv(f)
            continue
        if offline:
            raise RuntimeError(f"Missing cache {f.name} and --offline is set")
        print(f"  fetching OSM layer: {name}")
        if refresh:
            for t in TILE_DIR.glob(f"{name}_*.csv"):
                t.unlink()
        out[name] = fetch_layer(name)
        out[name].to_csv(f, index=False)
        meta[name] = {"count": len(out[name]), "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        META.write_text(json.dumps(meta, indent=2))
        print(f"  -> {name}: {len(out[name])} points saved")
    return out


if __name__ == "__main__":  # connection test: tiny query against every server
    q = '[out:json][timeout:25];nwr["amenity"="cafe"](12.93,77.61,12.94,77.63);out center qt;'
    for u in MIRRORS:
        try:
            r = requests.post(u, data={"data": q}, headers={"User-Agent": USER_AGENT}, timeout=40)
            print(u.split("/")[2], "-> HTTP", r.status_code, "|", r.text[:100].replace("\n", " "))
        except requests.RequestException as ex:
            print(u.split("/")[2], "-> FAILED:", type(ex).__name__, str(ex)[:100])
