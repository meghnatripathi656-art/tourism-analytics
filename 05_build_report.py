import json, pandas as pd
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

import os
P = os.path.dirname(os.path.abspath(__file__))
for _d in ("data", "charts", "models"): os.makedirs(os.path.join(P, _d), exist_ok=True)
res = json.load(open(f"{P}/data/model_results.json"))
rec = json.load(open(f"{P}/data/recommender_results.json"))

doc = Document()
sec = doc.sections[0]
sec.left_margin = sec.right_margin = Inches(0.9); sec.top_margin = sec.bottom_margin = Inches(0.8)
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
for name, size in [("Heading 1", 16), ("Heading 2", 13)]:
    s = doc.styles[name]; s.font.name = "Calibri"; s.font.size = Pt(size); s.font.bold = True; s.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
    s.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")

def para(text, bold=False, italic=False, size=None, align=None, space_after=6):
    p = doc.add_paragraph(); r = p.add_run(text); r.bold = bold; r.italic = italic
    if size: r.font.size = Pt(size)
    if align: p.alignment = align
    p.paragraph_format.space_after = Pt(space_after); return p

def bullets(items):
    for t in items:
        p = doc.add_paragraph(style="List Bullet"); p.paragraph_format.space_after = Pt(2)
        if isinstance(t, tuple):
            r = p.add_run(t[0]); r.bold = True; p.add_run(t[1])
        else: p.add_run(t)

def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr(); shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), color); tcPr.append(shd)

def table(df, widths=None, bold_row=None):
    t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, c in enumerate(df.columns):
        cell = t.rows[0].cells[i]; cell.text = ""; r = cell.paragraphs[0].add_run(str(c)); r.bold = True; r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(255, 255, 255); shade(cell, "1F4E79")
    for ri, row in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""; r = cells[i].paragraphs[0].add_run(f"{v:.3f}" if isinstance(v, float) else str(v)); r.font.size = Pt(9.5)
            if bold_row is not None and row.iloc[0] == bold_row: r.bold = True; shade(cells[i], "DDEBF7")
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths): row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2); return t

def fig(name, caption, w=5.6):
    doc.add_picture(f"{P}/charts/{name}.png", width=Inches(w)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    para(caption, italic=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)

# ------------------------------------------------------------ title
para("Tourism Experience Analytics", bold=True, size=24, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
para("Classification, Prediction and Recommendation System", size=14, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
para("Project Report  |  Meghna Tripathi", italic=True, size=11, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=14)

doc.add_heading("1. Project overview", 1)
para("Travel platforms want to know what visitors will enjoy, how they will travel and which attractions need attention. "
     "This project uses 52,930 visits by 33,530 users to the Indonesian destinations of Bali, Malang and Yogyakarta (2013-2022) to build three solutions: "
     "(1) a regression model that predicts the rating a visitor will give, (2) a classification model that predicts the visit mode "
     "(Business, Couples, Family, Friends, Solo), and (3) a recommendation system that ranks attractions for a user. "
     "All three are delivered in a Streamlit application together with an analytics dashboard.")

doc.add_heading("2. Data and cleaning", 1)
para("The dataset has nine linked tables: Transaction, User, City, Item, Type, Mode, Continent, Region and Country. "
     "Transactions refer to 30 rated attractions (Item.xlsx). The extra file Updated_Item.xlsx lists 1,698 attractions, but the additional "
     "1,668 rows are placeholder entries without any visits or ratings, so they were not used for modelling.")
para("Cleaning steps (all scripted in 01_data_cleaning.py):", bold=True, space_after=2)
bullets([
    "Checked duplicates, missing values and invalid ratings/months in Transaction: none found (ratings 1-5, months 1-12, 0 duplicate IDs).",
    "City names: 9 placeholder or missing names ('-' or blank) were standardised to 'Unknown'; leading/trailing spaces were stripped.",
    "User table: 4 users with missing CityId were set to 0 (the dataset's own 'unknown' key).",
    "Hierarchy consistency: where a user's Region or Continent disagreed with the Country/Region tables (1 and 1 rows), they were corrected from the master tables; 19 users whose country has no region (RegionId 0) kept their own continent.",
    "Dates standardised into a single VisitDate column; VisitMode IDs mapped to names.",
    "Joined Transaction + User + City/Region/Country/Continent + Item + Type into one table (52,930 rows, 28 columns).",
    "Feature engineering: Quarter, IsPeakSeason (Jun-Aug, Dec), IsDomestic (visitor from Indonesia), AttractionPopularity (visit count), UserVisitCount.",
    "Leakage control: user and attraction average ratings are NOT stored in the cleaned file; the attraction mean rating is computed on the training split only."])
para("A note on the attraction city: in Item.xlsx the AttractionCityId values 1, 2, 3 do not match City.xlsx. They correspond to Bali, Malang and Yogyakarta, "
     "which was verified from the attraction names and addresses.", italic=True, size=10)

doc.add_heading("3. Exploratory data analysis", 1)
fig("01_users_by_continent", "Figure 1: Australia & Oceania and Asia each provide about 29% of users, Europe 25%, America 15%, Africa 2%.", 4.6)
fig("02_top_countries", "Figure 2: Australia (8,848 users), the United Kingdom, the United States, Indonesia and Singapore lead.", 4.8)
fig("06_top_attractions", "Figure 3: Sacred Monkey Forest Sanctuary alone accounts for about 25% of all visits (13,198).", 5.2)
fig("07_attraction_avg_rating", "Figure 4: Waterbom Bali (4.65) and Bromo Tengger Semeru National Park (4.61) are rated highest; Kuta Beach (3.42) and Yogyakarta Palace (3.54) lowest.", 5.2)
fig("08_trend_year_month", "Figure 5: Visits peaked in 2016, collapsed in 2020 (COVID-19) and are highest in July-September.", 6.0)
fig("11_mode_by_attraction_type", "Figure 6: Visit mode share by attraction type: Water Parks are 61% family, Spas 43% solo, National Parks and Speciality Museums about 40% friends.", 5.6)
fig("09_mode_by_continent", "Figure 7: Europeans travel most as couples (51%); visitors from Australia & Oceania most often with family (39%).", 5.2)
para("Statistical checks: a chi-square test shows visit mode depends significantly on the visitor's continent "
     "(chi2 = 2,706, p < 0.001) and on the attraction type (chi2 = 5,979, p < 0.001). Overall 79.2% of ratings are 4-5 stars and only 6.2% are 1-2 stars.")

doc.add_heading("4. Modelling", 1)
para("Method: an 80/20 split grouped by UserId, so the same user never appears in both training and test data. All models use the same features.", space_after=4)

doc.add_heading("4.1 Regression: predicting the rating", 2)
para("Features: visitor continent/region/country, visit mode, year, month, peak-season flag, domestic flag, attraction type, destination, attraction, popularity and the attraction's training-set mean rating.", space_after=4)
reg = pd.DataFrame(res["regression"]); table(reg, [2.3, 0.8, 0.8, 0.8, 0.8], bold_row=res["best_regressor"])
para(f"LightGBM is best (R2 = 0.116, RMSE = 0.897 vs 0.954 for always predicting the mean). The R2 is low because a rating depends mostly on personal factors that are not in the data; "
     "the model is therefore useful for spotting low-satisfaction segments rather than predicting an individual's exact rating.")
fig("m4_reg_importance", "Figure 8: Split-count feature importance: visitor country, visit month, visit year and the attraction's average rating are used most.", 4.6)

doc.add_heading("4.2 Classification: predicting the visit mode", 2)
cls = pd.DataFrame(res["classification"])[["Model", "Accuracy", "Precision (weighted)", "Recall (weighted)", "F1 (weighted)", "F1 (macro)"]]
table(cls, [2.0, 0.75, 0.85, 0.8, 0.75, 0.7], bold_row=res["best_classifier"])
para("LightGBM gives the best accuracy (47.1%) and weighted F1 (0.416), against 41.8% accuracy for always predicting 'Couples'. "
     "The class-weighted variants lift the macro F1 (the rare classes) but lose accuracy; the trade-off is shown so a platform can choose according to how much it values rare segments.")
rep = res["classification_report_best"]
rep_df = pd.DataFrame([{"Visit mode": k, "Precision": v["precision"], "Recall": v["recall"], "F1": v["f1-score"], "Test visits": int(v["support"])} for k, v in rep.items()])
table(rep_df, [1.5, 1.0, 1.0, 1.0, 1.2])
para("Business (1.2% of visits) and Solo (8.5%) are rarely identified from location and attraction alone, whereas Couples and Family are predicted reasonably well.")
fig("m1_confusion_matrix", "Figure 9: Confusion matrix of the best classifier (row percentages).", 4.4)

doc.add_heading("4.3 Recommendation system", 2)
para("Because 79% of users have a single visit, the recommender is built on 30 attractions and a user-item matrix with 4.5% density. Four approaches were compared with a leave-one-out test on 7,934 users with 2+ attractions: "
     "one visited attraction is hidden and the system must rank it among the user's unvisited attractions.", space_after=4)
bullets([("Popularity baseline: ", "mean rating and visit volume."),
         ("Collaborative filtering (rating-based and co-visit): ", "item-item cosine similarity on the user-item matrix."),
         ("Content-based filtering: ", "similarity of attraction type and destination."),
         ("Hybrid: ", "60% co-visit CF + 20% content + 20% popularity.")])
rec_df = pd.DataFrame(rec).fillna("n/a")
table(rec_df, [2.8, 0.8, 1.0, 0.9], bold_row="Hybrid")
para("The hybrid recommender is best: the right attraction is in the top 5 for 79.5% of users (HitRate@5) with MAP@5 = 0.51, versus 60.2% and 0.44 for the popularity baseline. "
     "The rating-based CF is weak (RMSE 1.09 vs 0.90 for the item mean) because most users rate only one attraction, so co-visit patterns are more informative than rating deviations.")
fig("r1_recommender_comparison", "Figure 10: Recommender comparison (HitRate@5 and MAP@5).", 4.8)

doc.add_heading("5. Streamlit application", 1)
para("The app (app.py) has four tabs:", space_after=2)
bullets([("Predict & Recommend: ", "the user enters continent, country, month, preferred attraction type, optional visit mode and attractions already visited. The app shows the predicted visit-mode probabilities and the top 5 recommended attractions, re-ranked by how well each attraction suits that visit mode."),
         ("Rating Predictor: ", "estimates the rating for a visitor-attraction combination and flags low expected satisfaction."),
         ("Dashboard: ", "interactive KPIs and charts (top attractions, top countries, user segments, seasonality, attraction types), filterable by continent and year."),
         ("Model Results: ", "the comparison tables for all three tasks.")])

doc.add_heading("6. Business insights and recommendations", 1)
bullets([
    ("Target segments: ", "Australian and Asian visitors are the largest groups, and Australians travel most as families: promote family packages (water parks, beaches) there, and couple packages (waterfalls, nature areas, religious sites) for European visitors."),
    ("Fix the weak spots: ", "Kuta Beach (3.42) and Yogyakarta Palace (3.54) have the lowest ratings despite high volumes. Crowd management, cleanliness and clearer expectations would lift satisfaction at the biggest volume drivers."),
    ("Spread the demand: ", "about a quarter of all visits go to one attraction. Recommending comparable, highly-rated alternatives (Tegenungan Waterfall, Tanah Lot, Uluwatu) can ease congestion."),
    ("Seasonality: ", "visits peak from July to September; plan staffing and offers accordingly, and run shoulder-season promotions."),
    ("Solo travellers: ", "they are over-represented at spas and neighbourhood sites: spa and wellness bundles suit them."),
    ("Retention: ", "recommendations based on what similar users also visited reach 79.5% HitRate@5, so follow-up emails with 3-5 suggested attractions are a practical retention tool.")])

doc.add_heading("7. Limitations", 1)
bullets(["All visits are to three Indonesian destinations, so findings do not transfer to other regions.",
         "Most users have only one visit, which limits personalised collaborative filtering and the use of previous visit modes.",
         "Visit mode and rating are only moderately predictable from the available fields; adding trip length, group size, budget or review text would help.",
         "The Business class has very few examples (623) and is rarely predicted."])

doc.add_heading("8. Deliverables", 1)
bullets(["data/tourism_clean.csv: cleaned and merged dataset; data/cleaning_log.txt: cleaning steps.",
         "01_data_cleaning.py, 02_eda.py, 03_models.py, 04_recommender.py: source code (run in this order).",
         "app.py: Streamlit application (streamlit run app.py); models/: trained models; charts/: all figures.",
         "This report and the presentation."])
doc.save(f"{P}/Tourism_Experience_Analytics_Report.docx"); print("saved")
