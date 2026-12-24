<<<<<<< HEAD
# 🏙️ Bangalore Rent Optimizer
**Data analytics + machine learning project:** find the best-value neighbourhood and spot overpriced rentals in Bangalore using real rent listings, real OpenStreetMap data and an ML fair-rent model.

> Most rental sites sort by price. This app scores homes on **value for your priorities**: affordability, ML deal quality, lifestyle, transit, safety proxy and commute to your office.

## What it does
| Layer | What happens |
|---|---|
| **Data engineering** | Cleans 886 Bangalore listings (Kaggle), parses floors, removes outliers, geocodes every locality (OSM Nominatim) |
| **Real geo-data** | Downloads cafes, supermarkets, parks, bus stops, metro stations, police stations, hospitals and street lamps from OpenStreetMap (Overpass) |
| **Feature engineering** | BallTree/haversine counts within 0.5-2 km, nearest metro/police/hospital, distance to tech hubs |
| **Machine learning** | Baseline vs Ridge vs Random Forest vs tuned Gradient Boosting; log-rent target; CV + hold-out test; permutation importance |
| **Deal detection** | Out-of-fold fair-rent prediction → *Good deal / Fair / Overpriced* flag (±15%) |
| **Dashboard** | Streamlit: personalised ranking, map, hidden-gem neighbourhoods, comparison radar, market EDA, rent predictor, model report |

## Run it
```bash
pip install -r requirements.txt
python run_pipeline.py        # one-time, needs internet (~15-30 min: Nominatim allows 1 request/sec)
streamlit run app.py
python -m pytest tests        # optional: unit + end-to-end tests (offline)
```
`python run_pipeline.py --refresh` re-downloads OSM data; `--offline` uses cached files only.

## Project structure
```
run_pipeline.py      # clean -> geocode -> OSM -> features -> ML -> scored data
app.py               # Streamlit dashboard (6 tabs)
src/cleaning.py      src/geocode.py   src/osm.py
src/features.py      src/model.py     src/scoring.py   src/config.py
tests/               # parsing, haversine, full pipeline, model-beats-baseline
```

## Scoring (transparent)
Each factor → 0-1 percentile → weighted average with **your** slider weights → 0-100.
`Affordability` (cheap for its BHK) · `Deal quality` (rent vs ML fair rent) · `Lifestyle` · `Transit` · `Safety proxy` · `Short commute`.

## Results (fill in after your run)
| Model | R² | MAE (₹) |
|---|---|---|
| Baseline | | |
| Best model | | |

Top drivers of rent: *(copy from the Model report tab)*

## Limitations (be upfront in interviews)
- Safety is a **proxy** (police, street lights, hospitals nearby), not crime data. Plug in NCRB/BCP data if you obtain it.
- Rent listings are from **Apr-Jul 2022**; OSM data is live. Use relative comparisons and fair-rent estimates as a negotiation guide.
- Localities are geocoded to area centres; commute is straight-line × 1.3.
- OSM tagging density differs by area.

## Ideas to extend
Live listing scraping (with permission/ToS check), SHAP explanations, real commute times (OpenRouteService), rent trend by month, Docker + Streamlit Cloud deploy.

## Resume bullets
- Built an end-to-end rent analytics platform: geocoded 880+ listings and engineered 15+ geospatial features from 8 OpenStreetMap layers (BallTree/haversine).
- Trained and compared 4 regression models with CV and permutation importance; best model reached R² = __ (MAE ₹__); used out-of-fold predictions to flag overpriced listings.
- Shipped a 6-tab Streamlit app with personalised multi-criteria scoring, hidden-gem detection and a fair-rent predictor; covered with pytest.
=======
# bangalore_rent_optimization
>>>>>>> 9b39518e435715e2c1332a9d59dd07245e6a12ac
