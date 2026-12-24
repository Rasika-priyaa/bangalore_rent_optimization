"""One command builds everything: clean -> geocode -> OSM -> features -> ML -> scored dataset.

    python run_pipeline.py              # full run (needs internet; first run ~10-20 min because of API limits)
    python run_pipeline.py --refresh    # re-download OSM data (keeps geocode cache)
    python run_pipeline.py --offline    # use caches only (no internet)
"""
import argparse
import json
from datetime import datetime, timezone
from src import cleaning, features, geocode, model, osm, scoring
from src.config import PROC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download OpenStreetMap layers")
    ap.add_argument("--offline", action="store_true", help="never call the internet; use cached files")
    a = ap.parse_args()

    print("1/5 Cleaning rent data")
    df, rep = cleaning.load_clean()
    print("  ", rep)

    print("2/5 Geocoding localities (OpenStreetMap Nominatim)")
    geo = geocode.geocode_localities(df["Locality"].unique(), offline=a.offline)
    found = geo.dropna(subset=["lat"])
    df = df.merge(found, on="Locality", how="inner")
    rep["geocoded_listings"] = len(df)
    print(f"   localities resolved: {len(found)}/{len(geo)}  | listings kept: {len(df)}")

    print("3/5 Downloading real map data (OpenStreetMap Overpass)")
    layers = osm.load_osm(refresh=a.refresh, offline=a.offline)
    print("  ", {k: len(v) for k, v in layers.items()})

    print("4/5 Building geo features")
    loc = features.build_locality_features(found, layers)
    df = df.drop(columns=["lat", "lon"], errors="ignore").merge(loc, on="Locality", how="inner")
    loc.to_csv(PROC / "localities.csv", index=False)

    print("5/5 Training models")
    scored, report = model.train(df)
    scored = scoring.add_listing_components(scored)
    scored.to_csv(PROC / "listings_scored.csv", index=False)

    meta = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "cleaning": rep,
            "osm_counts": {k: len(v) for k, v in layers.items()}, "best_model": report["best_model"]}
    (PROC / "pipeline_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nDone. Best model: {report['best_model']} | OOF R2={report['oof_metrics']['R2']} "
          f"| MAE=Rs{report['oof_metrics']['MAE']:,.0f}\nNow run:  streamlit run app.py")


if __name__ == "__main__":
    main()
