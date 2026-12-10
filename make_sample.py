"""
Makes sample_data/catalog_sample.csv: the 200 most-liked anime of catalog.csv, with shortened synopses.
It is a small, human-readable peek at the data (the full files are built by build_data.py).
Run:  python make_sample.py
"""
import os

import numpy as np
import pandas as pd

from common import CATALOG_FILE, CF_FILE

df = pd.read_csv(CATALOG_FILE)
pop = np.load(CF_FILE)["popularity"]
sample = df.iloc[np.argsort(-pop)[:200]].copy()
sample["synopsis"] = sample["synopsis"].fillna("").str[:200]
os.makedirs("sample_data", exist_ok=True)
sample.to_csv("sample_data/catalog_sample.csv", index=False)
print("Wrote sample_data/catalog_sample.csv with", len(sample), "rows")
