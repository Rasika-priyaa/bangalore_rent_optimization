"""TEST-ONLY synthetic caches so the pipeline can be verified offline. Never used by the real app."""
import hashlib
import numpy as np
import pandas as pd


def make_mock_caches(ext_dir, localities, seed=0):
    rng = np.random.default_rng(seed)

    def coord(s):
        h = int(hashlib.md5(s.encode()).hexdigest(), 16)
        return 12.85 + (h % 3000) / 3000 * 0.30, 77.50 + ((h // 3000) % 3000) / 3000 * 0.28

    ll = [coord(l) for l in localities]
    pd.DataFrame({"Locality": list(localities), "lat": [a for a, _ in ll], "lon": [b for _, b in ll],
                  "query": "mock"}).to_csv(ext_dir / "geocode_cache.csv", index=False)
    for layer, n in {"cafe": 1500, "supermarket": 1200, "park": 400, "bus_stop": 5000, "metro": 60,
                     "police": 120, "hospital": 300, "street_lamp": 8000}.items():
        pd.DataFrame({"lat": rng.uniform(12.80, 13.20, n), "lon": rng.uniform(77.45, 77.80, n),
                      "name": None}).to_csv(ext_dir / f"osm_{layer}.csv", index=False)
