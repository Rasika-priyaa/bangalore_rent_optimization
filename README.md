# 🏙️ Bangalore Rent Optimizer

**Find the best-value place to rent in Bangalore, not just the cheapest.**
An end-to-end data analytics and machine learning project that combines real rent listings, real OpenStreetMap data and a fair-rent prediction model, delivered as an interactive Streamlit dashboard.

> Most rental sites sort by price. This app scores every listing on **value for *your* priorities** (affordability, ML deal quality, lifestyle, transit, safety proxy and commute) and tells you whether a quoted rent is **fair, a good deal, or overpriced**.

---

## ✨ Features

| Page | What it does |
|---|---|
| 🏠 **Find my home** | Filter by budget, BHK, furnishing and tenant type. Set what matters to you with sliders and choose your office location. See a ranked shortlist, a map and a *Good deal / Fair / Overpriced* tag for each listing. |
| 🏘️ **Neighbourhoods** | Ranks areas by your score, highlights **hidden gems** (high score, below-median rent per sq ft) and compares up to 3 areas on a radar chart. |
| 📊 **Market insights** | Rent distribution, rent per sq ft by BHK, cheapest and priciest areas, furnishing effect and a correlation heatmap. |
| 🤖 **Rent predictor** | Enter a flat's details and the owner's quoted rent. Get a fair-rent estimate with a typical range and a verdict. |
| 🧪 **Model report** | Model comparison, accuracy metrics, feature importance and actual vs predicted rent. |
| ℹ️ **Methodology** | Data sources, scoring method and limitations. |

## 🔧 How it works

```
Kaggle rent CSV ──► clean ──► geocode localities (Nominatim)
                                    │
OpenStreetMap (Overpass) ──► cafes, shops, parks, bus stops, metro,
                             police, hospitals, street lamps
                                    │
                         geo features per locality (BallTree + haversine)
                                    │
                    train & compare 4 models ──► fair rent per listing
                                    │
                  scored CSV + saved model ──► Streamlit dashboard
```

1. **Data engineering:** loads the Kaggle *House Rent Prediction* dataset, keeps Bangalore, removes outliers, parses floor numbers and standardises locality names.
2. **Geocoding:** finds coordinates for each locality with OpenStreetMap Nominatim (cached, rate-limited).
3. **Real map data:** downloads 8 OpenStreetMap layers with the Overpass API, split into small tiles with retries and per-tile caching, so an interrupted run resumes where it stopped.
4. **Feature engineering:** counts places within 0.5 to 2 km and finds the nearest metro, police station and hospital using a BallTree with haversine distance.
5. **Machine learning:** predicts `log(rent)` and compares four models with cross-validation and a hold-out test set.
6. **Deal detection:** every listing gets an **out-of-fold** fair-rent prediction (made by a model that never saw it). Actual rent more than 15% below the prediction is a *Good deal*, and more than 15% above is *Overpriced*.
7. **Dashboard:** the app only loads the saved results, so it starts fast and needs no internet.

## 📦 Data

| Source | Used for | Size |
|---|---|---|
| Kaggle *House Rent Prediction Dataset* | Rent, size, BHK, furnishing, floor, tenant type | 886 Bangalore listings, **808 used** after cleaning and geocoding |
| OpenStreetMap Nominatim | Locality coordinates | 369 of 423 localities located |
| OpenStreetMap Overpass | Points of interest | 1,208 cafes · 1,171 supermarkets · 2,144 parks · 3,612 bus stops · 97 metro stations · 148 police stations · 1,147 hospitals · 6,091 street lamps |

Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), available under the ODbL.

## 🤖 Models and results

Target: `log(rent)`. About 21 features: listing details (BHK, size, bathrooms, floor, furnishing, area type, tenant type) plus geo features (coordinates, cafes within 1 km, bus stops within 500 m, nearest metro, police and hospitals, distance to the nearest tech hub, safety proxy). 80/20 train/test split, 5-fold cross-validation, `RandomizedSearchCV` for the boosting model.

| Model | R² (test) | MAE (₹) |
|---|---|---|
| Baseline (median rent) | -0.09 | 12,175 |
| Ridge regression | 0.67 | 6,168 |
| Random Forest | 0.75 | 5,787 |
| **Gradient Boosting (selected)** | **0.73** | **5,905** |

The selected model is the one with the lowest cross-validation error. Its **out-of-fold** performance on all 808 listings is **R² = 0.727** with a **mean absolute error of about ₹5,300**, less than half the baseline error.

## 🎯 Scoring

Every factor becomes a 0 to 1 percentile, then a weighted average using **your** slider weights gives a score from 0 to 100.

| Factor | Meaning |
|---|---|
| Affordability | Cheap for its BHK size |
| Deal quality (ML) | How far the rent is below the model's fair rent |
| Lifestyle | Cafes, supermarkets and parks nearby |
| Transit | Distance to metro and bus-stop density |
| Safety proxy | Police stations, street lamps and hospitals nearby |
| Short commute | Distance to your chosen office |

## 🚀 Run it locally

Requires Python 3.10+ (tested on 3.11).

```bash
git clone https://github.com/<your-username>/bangalore_rent_optimization.git
cd bangalore_rent_optimization

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py           # one-time build, needs internet (see note below)
streamlit run app.py
```

**About the one-time build:** Nominatim allows 1 request per second and the free Overpass servers are often busy, so the first run can take from 30 minutes to a couple of hours. Everything downloaded is cached, so it is safe to stop (`Ctrl + C`) and run again. To retry automatically:

```bash
until python run_pipeline.py; do echo "Server busy - retrying in 2 minutes..."; sleep 120; done
```

Other options: `python run_pipeline.py --refresh` re-downloads the map data, and `python run_pipeline.py --offline` uses cached files only.

Run the tests (offline, uses synthetic fixtures): `python -m pytest tests`

## 📁 Project structure

```
run_pipeline.py        # clean -> geocode -> OSM -> features -> ML -> scored data
app.py                 # Streamlit dashboard (6 tabs)
src/
  config.py            # paths, Bangalore bounding box, OSM layers, tech hubs
  cleaning.py          # load and clean the rent data
  geocode.py           # Nominatim geocoding with cache
  osm.py               # Overpass downloads (tiled, retried, resumable)
  features.py          # geospatial features (BallTree + haversine)
  model.py             # model comparison, tuning, out-of-fold deal flags
  scoring.py           # transparent weighted score
tests/                 # parsing, distance, full pipeline, model-beats-baseline
data/raw/              # Kaggle CSV
data/external/         # cached geocoding + OSM downloads
data/processed/        # scored listings and locality features
models/                # saved model and report
```

## ⚠️ Limitations

- **Safety is a proxy**, built from police stations, street lamps and hospitals nearby. It is not crime data.
- **Rent listings are from April to July 2022.** Use fair-rent estimates for relative comparison and negotiation, not as a current market quote.
- **Localities are geocoded to area centres**, and 54 of 423 locality names could not be found, so those listings are excluded. A few matches may land in the wrong part of the city.
- **OpenStreetMap tagging density varies** by area, which can under-count cafes or street lamps in some places.
- **Commute is a straight-line distance × 1.3**, not live traffic or real routes.
- With about 800 listings, predictions are approximate, and rare property types have wider error.

## 🛠️ Tech stack

Python · pandas · NumPy · scikit-learn · Plotly · Streamlit · OpenStreetMap (Nominatim and Overpass) · pytest

## 🔮 Ideas for future work

Live listings data, real crime or safety data, real commute times (for example OpenRouteService), SHAP explanations, rent trends over time, and a Docker or Streamlit Community Cloud deployment.

## 📄 License

Code: MIT (add a `LICENSE` file). Map data © OpenStreetMap contributors (ODbL). Rent dataset: see its Kaggle page for terms.