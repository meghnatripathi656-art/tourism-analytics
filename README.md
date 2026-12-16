# Tourism Experience Analytics

Classification, prediction and recommendation system (Bali, Malang, Yogyakarta).

## Run order
```
pip install -r requirements.txt
python 01_data_cleaning.py     # cleans + merges the 9 tables  -> data/tourism_clean.csv, data/cleaning_log.txt
python 02_eda.py               # EDA charts                    -> charts/, data/eda_summary.txt
python 03_models.py            # regression + classification   -> models/, data/model_results.json
python 04_recommender.py       # recommendation system         -> models/recommender.pkl
python 05_build_report.py      # (optional) rebuilds the Word report
streamlit run app.py           # web app
```
The raw Excel files are in `Tourism Dataset/`. Trained models are already included in `models/`.

## Results (test set, users never seen in training)
- Visit mode (LightGBM): accuracy 0.471, weighted F1 0.416 (majority baseline 0.418 / 0.247)
- Rating (LightGBM): R2 0.116, RMSE 0.897 (mean baseline 0.954)
- Recommender (hybrid): HitRate@5 0.795, MAP@5 0.509 (popularity baseline 0.602 / 0.436)
