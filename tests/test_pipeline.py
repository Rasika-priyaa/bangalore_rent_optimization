import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cleaning import normalize_locality, parse_floor  # noqa: E402
from src.features import haversine_km  # noqa: E402


def test_parse_floor():
    assert parse_floor("3 out of 4") == (3, 4)
    assert parse_floor("Ground out of 16") == (0, 16)
    assert parse_floor("Upper Basement out of 5") == (-1, 5)
    assert parse_floor("Ground")[0] == 0
    assert np.isnan(parse_floor("weird")[0])


def test_normalize_locality():
    assert normalize_locality("  btm  layout ") == "BTM Layout"
    assert normalize_locality("whitefield") == "Whitefield"
    assert normalize_locality("jp nagar phase 7, jp nagar") == "J P Nagar Phase 7, J P Nagar"


def test_haversine_known_distance():
    # Majestic -> Whitefield (ITPL) is roughly 17-19 km straight line
    d = float(haversine_km(12.9767, 77.5713, 12.9856, 77.7360))
    assert 16 < d < 19


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    base = tmp_path_factory.mktemp("rent")
    (base / "data" / "external").mkdir(parents=True)
    env = {**os.environ, "RENT_DATA_DIR": str(base), "PYTHONPATH": str(ROOT)}
    sys.path.insert(0, str(ROOT / "tests"))
    os.environ["RENT_DATA_DIR"] = str(base)
    from fixtures import make_mock_caches
    from src.cleaning import load_clean
    locs = load_clean()[0]["Locality"].unique()
    make_mock_caches(base / "data" / "external", locs)
    r = subprocess.run([sys.executable, "run_pipeline.py", "--offline"], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return base, r.stdout


def test_pipeline_outputs(built):
    base, _ = built
    df = pd.read_csv(base / "data" / "processed" / "listings_scored.csv")
    assert len(df) > 700
    for c in ["fair_rent", "deal", "c_afford", "c_deal", "c_lifestyle", "c_transit", "c_safety", "metro_km"]:
        assert c in df.columns and df[c].notna().all(), c
    assert set(df["deal"]) <= {"Good deal", "Fair", "Overpriced"}
    assert (base / "models" / "rent_model.joblib").exists()


def test_model_beats_baseline(built):
    base, _ = built
    rep = json.loads((base / "models" / "model_report.json").read_text())
    comp = {r["model"]: r for r in rep["comparison"]}
    assert comp[rep["best_model"]]["MAE"] < comp["Baseline (median rent)"]["MAE"] * 0.8
