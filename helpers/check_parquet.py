from pathlib import Path
import pandas as pd
base = Path.home() / "pl1358-01/project_data/worksof/criticality/high0.5"
df = pd.read_parquet(base / "00004.parquet")
print("PARQUET COLS:", list(df.columns))
print(df.head(5))
for c in df.columns:
    if df[c].nunique() < 25:
        print(f"  {c} unique:", df[c].unique()[:15])
p = pd.read_csv(base / "final_model_ep5_cut78/participants_ep5_cut78.csv")
print("PARTICIPANTS COLS:", list(p.columns)[:12])
print(p[["id", "group", "teng", "h_q+4__auc_N2"]].head(3))
