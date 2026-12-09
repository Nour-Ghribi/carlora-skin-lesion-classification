"""Download a public ISIC Archive collection (images + metadata) for external validation.

    python scripts/download_isic.py --collection 249 --out ../external/bcn20000

Collection 249 is BCN20000 (Hospital Clinic de Barcelona, dermoscopic, CC-BY-NC).
Writes <out>/metadata.csv and <out>/images/<isic_id>.jpg. Re-running skips images
already downloaded with the right size.
"""
import argparse, json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

API = "https://api.isic-archive.com/api/v2/images/search/"


def get_json(url, tries=5):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 ** i)


def fetch(row, img_dir, tries=5):
    dst = img_dir / f"{row['isic_id']}.jpg"
    if dst.exists() and dst.stat().st_size == row["size"]:
        return "skip"
    for i in range(tries):
        try:
            urllib.request.urlretrieve(row["url"], dst)
            return "ok"
        except Exception:
            if i == tries - 1:
                return "fail"
            time.sleep(2 ** i)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--collection", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    img_dir = a.out / "images"; img_dir.mkdir(parents=True, exist_ok=True)

    meta = a.out / "metadata.csv"
    if not meta.exists():
        rows, url = [], f"{API}?collections={a.collection}&limit=100"
        while url:
            d = get_json(url)
            for r in d["results"]:
                c = r["metadata"].get("clinical", {}); q = r["metadata"].get("acquisition", {})
                rows.append({"isic_id": r["isic_id"], "url": r["files"]["full"]["url"], "size": r["files"]["full"]["size"],
                             "license": r["copyright_license"], "image_type": q.get("image_type"),
                             **{k: c.get(k) for k in ["diagnosis_1", "diagnosis_2", "diagnosis_3", "diagnosis_confirm_type",
                                                      "lesion_id", "patient_id", "sex", "age_approx", "anatom_site_1",
                                                      "fitzpatrick_skin_type"]}})
            url = d.get("next")
            print(f"metadata: {len(rows)}/{d['count']}", end="\r", flush=True)
        pd.DataFrame(rows).to_csv(meta, index=False); print()
    df = pd.read_csv(meta)
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda r: fetch(r, img_dir), df.to_dict("records")))
    print({k: res.count(k) for k in set(res)}, "->", img_dir)


if __name__ == "__main__":
    main()
