# Tourism Experience Analytics

Classification, prediction and recommendation system for tourist attractions in Bali, Malang and Yogyakarta (Indonesia), with a Streamlit app.

**Live app:** https://tourism-analytics-ako7fvvi3hbscsappwhvdd.streamlit.app

## What this project does
Using 52,930 visits by 33,530 users (2013-2022), it solves three problems:

| Task | Goal | Best model | Result (test set, unseen users) |
|---|---|---|---|
| Regression | Predict the rating a visitor will give | LightGBM | R2 0.116, RMSE 0.897 (baseline 0.954) |
| Classification | Predict the visit mode (Business, Couples, Family, Friends, Solo) | LightGBM | Accuracy 47.1%, weighted F1 0.416 (baseline 41.8% / 0.247) |
| Recommendation | Rank attractions for a user | Hybrid (co-visit CF + content + popularity) | HitRate@5 79.5%, MAP@5 0.51 (baseline 60.2% / 0.44) |

## Streamlit app
- **Predict & Recommend:** enter country, month, attraction type and visited places to get visit-mode probabilities and the top 5 attractions.
- **Rating Predictor:** expected rating for a visitor and attraction.
- **Dashboard:** KPIs and interactive charts (top attractions, countries, segments, seasonality).
- **Model Results:** comparison tables for all models.

## Project structure

    app.py                  Streamlit application
    01_data_cleaning.py     cleans and merges the 9 tables
    02_eda.py               exploratory data analysis and charts
    03_models.py            regression and classification models
    04_recommender.py       recommendation system and evaluation
    05_build_report.py      builds the Word report
    Tourism Dataset/        raw Excel files (9 tables)
    data/                   cleaned dataset, cleaning log, model results
    models/                 trained models (.pkl)
    charts/                 EDA and model charts
    requirements.txt        Python packages

## How to run

    pip install -r requirements.txt
    python 01_data_cleaning.py
    python 02_eda.py
    python 03_models.py
    python 04_recommender.py
    streamlit run app.py

The trained models are already included, so `streamlit run app.py` works without running the scripts.

## Method in short
- **Cleaning:** standardised placeholder city names, fixed user region/continent mismatches, handled missing city ids, unified dates, merged all tables.
- **Features:** continent, region, country, month, year, peak-season flag, domestic flag, attraction type, destination, popularity.
- **Validation:** 80/20 split grouped by user (no user in both train and test). Average ratings are computed on training data only to avoid leakage.
- **Models compared:** Ridge/Logistic Regression, Random Forest, XGBoost, LightGBM (plus class-weighted variants for classification).
- **Recommender compared:** popularity baseline, rating-based CF, co-visit CF, content-based, hybrid (leave-one-out on 7,934 users).

## Key insights
- Australia is the largest source market; Europeans travel mostly as couples, Australians as families.
- Water parks are 61% family visits; spas are 43% solo.
- Kuta Beach (3.42) and Yogyakarta Palace (3.54) are the lowest rated; Waterbom Bali (4.65) is the highest.
- Visits peak from July to September and collapsed in 2020.

## Limitations
- Data covers only three Indonesian destinations and 30 rated attractions.
- Most users have a single visit, which limits personalised recommendations.
- Business and Solo visit modes are rare and hard to predict from the available fields.

## Author
Meghna Tripathi
