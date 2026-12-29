"""导出可审计的食材价格/营养清单与 DRIs 需求表。"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = json.loads((ROOT / "data/dataset.json").read_text(encoding="utf-8"))
meta_cols = ["name", "group", "gi", "tags", "price_kg_market", "edible_pct", "price_kg", "cap_g",
             "china_id", "usda_id", "usda_proxy_id", "usda_fallback_id",
             "proxy_filled_nutrients", "fallback_filled_nutrients",
             "eaa_median_ratio_imputed", "missing_nutrients_zero", "source"]
cols = meta_cols + list(D["foods"][0]["nutrients"].keys())
with (ROOT / "data/food_catalog.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for food in D["foods"]:
        row = {}
        for k in meta_cols:
            v = food.get(k, "")
            if isinstance(v, list):
                v = ";".join(v)
            row[k] = v
        row.update(food["nutrients"])
        w.writerow(row)

with (ROOT / "data/dris_requirements.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["nutrient"] + list(D["requirements"].keys()) + ["UL"])
    keys = list(D["requirements"]["male_30_49"].keys())
    for k in keys + [k for k in D["ul"] if k not in keys]:
        w.writerow([k] + [D["requirements"][p].get(k, "") for p in D["requirements"]]
                   + [D["ul"].get(k, "")])
print("exported data/food_catalog.csv and data/dris_requirements.csv")
