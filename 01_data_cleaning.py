"""
Step 1: Data cleaning, merging and feature engineering
Tourism Experience Analytics project
Output: data/tourism_clean.csv, data/cleaning_log.txt
"""
import pandas as pd, numpy as np, os
BASE = os.path.dirname(os.path.abspath(__file__))

RAW = os.path.join(BASE, "Tourism Dataset")
OUT = os.path.join(BASE, "data"); os.makedirs(OUT, exist_ok=True)
log = []
def note(msg):
    print(msg); log.append(msg)

# ---------- 1. Load ----------
T  = pd.read_excel(f"{RAW}/Transaction.xlsx")
U  = pd.read_excel(f"{RAW}/User.xlsx")
C  = pd.read_excel(f"{RAW}/City.xlsx")
Ty = pd.read_excel(f"{RAW}/Type.xlsx")
M  = pd.read_excel(f"{RAW}/Mode.xlsx")
Cn = pd.read_excel(f"{RAW}/Continent.xlsx")
Co = pd.read_excel(f"{RAW}/Country.xlsx")
R  = pd.read_excel(f"{RAW}/Region.xlsx")
I  = pd.read_excel(f"{RAW}/Item.xlsx")
note(f"Loaded: Transaction {T.shape}, User {U.shape}, City {C.shape}, Item {I.shape}")

# ---------- 2. Transaction cleaning ----------
note(f"Duplicate transactions: {T.duplicated().sum()}, duplicate TransactionId: {T.TransactionId.duplicated().sum()}")
T = T.drop_duplicates()
note(f"Missing values in Transaction: {int(T.isna().sum().sum())}")
bad_rating = (~T.Rating.between(1, 5)).sum()
bad_month  = (~T.VisitMonth.between(1, 12)).sum()
note(f"Ratings outside 1-5: {bad_rating}; months outside 1-12: {bad_month}")
T = T[T.Rating.between(1, 5) & T.VisitMonth.between(1, 12)]
# standard date column
T["VisitDate"] = pd.to_datetime(dict(year=T.VisitYear, month=T.VisitMonth, day=1))
# map visit mode id -> name
T = T.merge(M.rename(columns={"VisitModeId": "VisitMode", "VisitMode": "VisitModeName"}), on="VisitMode", how="left")
note(f"Visit modes present: {T.VisitModeName.value_counts().to_dict()}")

# ---------- 3. City / User cleaning ----------
# '-' and NaN city names are placeholders for 'unknown'
C["CityName"] = C["CityName"].fillna("Unknown").astype(str).str.strip()
C.loc[C.CityName.isin(["-", ""]), "CityName"] = "Unknown"
note(f"Cities with placeholder/missing name set to 'Unknown': {(C.CityName=='Unknown').sum()}")

# users: 4 missing CityId -> 0 (the dataset's own 'unknown' key)
miss_city = U.CityId.isna().sum()
U["CityId"] = U.CityId.fillna(0).astype(int)
note(f"Users with missing CityId filled with 0 (unknown): {miss_city}")

# Fix hierarchy inconsistencies: RegionId should agree with Country, ContinentId with Region
U = U.merge(Co[["CountryId", "Country", "RegionId"]].rename(columns={"RegionId": "RegionId_fix"}), on="CountryId", how="left")
# (only when the Country table actually knows the region; RegionId 0 = unknown, keep the user's own values)
ok = U.RegionId_fix != 0
fix_region = ((U.RegionId != U.RegionId_fix) & ok).sum()
U.loc[ok, "RegionId"] = U.loc[ok, "RegionId_fix"]
U = U.drop(columns="RegionId_fix")
U = U.merge(R[["RegionId", "Region", "ContinentId"]].rename(columns={"ContinentId": "ContinentId_fix"}), on="RegionId", how="left")
okc = (U.RegionId != 0) & (U.ContinentId_fix != 0)
fix_cont = ((U.ContinentId != U.ContinentId_fix) & okc).sum()
U.loc[okc, "ContinentId"] = U.loc[okc, "ContinentId_fix"]
U = U.drop(columns="ContinentId_fix")
note(f"Rows where RegionId disagreed with Country (corrected): {fix_region}; ContinentId disagreed with Region (corrected): {fix_cont}")
U = U.merge(Cn, on="ContinentId", how="left")
U = U.merge(C[["CityId", "CityName"]].rename(columns={"CityName": "UserCity"}), on="CityId", how="left")
U["UserCity"] = U.UserCity.fillna("Unknown")

# ---------- 4. Attraction table ----------
I = I.merge(Ty, on="AttractionTypeId", how="left")
# NOTE: in Item.xlsx AttractionCityId (1,2,3) is NOT the CityId of City.xlsx; ids map to the
# three Indonesian destinations visible in the attraction names/addresses.
I["AttractionCity"] = I.AttractionCityId.map({1: "Bali", 2: "Malang", 3: "Yogyakarta"})
I["AttractionAddress"] = I.AttractionAddress.fillna("Unknown").str.strip()
note(f"Attraction types: {I.AttractionType.nunique()}; attractions: {len(I)}")

# ---------- 5. Merge ----------
df = (T.merge(U, on="UserId", how="left")
        .merge(I, on="AttractionId", how="left"))
note(f"Merged dataset: {df.shape}; missing after merge: {int(df[['Country','Region','Continent','AttractionType']].isna().sum().sum())}")

# ---------- 6. Feature engineering ----------
df = df.sort_values(["VisitDate", "TransactionId"]).reset_index(drop=True)
df["Quarter"] = df.VisitDate.dt.quarter
df["IsPeakSeason"] = df.VisitMonth.isin([6, 7, 8, 12]).astype(int)
# attraction popularity & average rating (global)
att = df.groupby("AttractionId").Rating.agg(AttractionPopularity="count").reset_index()
df = df.merge(att, on="AttractionId", how="left")
# user level profile features
# (user/attraction AVERAGE ratings are NOT stored here: they would leak the target. They are computed
#  on the training split only inside the modelling script.)
usr = df.groupby("UserId").agg(UserVisitCount=("Rating", "count")).reset_index()
df = df.merge(usr, on="UserId", how="left")
# 'domestic' flag: user from Indonesia
df["IsDomestic"] = (df.Country == "Indonesia").astype(int)

df.to_csv(f"{OUT}/tourism_clean.csv", index=False)
open(f"{OUT}/cleaning_log.txt", "w").write("\n".join(log))
note(f"Saved cleaned dataset {df.shape} -> data/tourism_clean.csv")
print(df.head(3).T)
