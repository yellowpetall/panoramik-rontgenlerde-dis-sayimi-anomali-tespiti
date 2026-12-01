import json
import random
from pathlib import Path
from collections import Counter

dentex_root = Path(r"C:\Users\ceyda\OneDrive\Masaüstü\26-27 GÜZ\Ara Proje\Git\panoramik-rontgenlerde-dis-sayimi-anomali-tespiti\training_data")

# 1. quadrant JSON içindeki gerçek görüntü sayısını doğrula
q_json = dentex_root / "quadrant" / "train_quadrant.json"
if q_json.exists():
    q_data = json.loads(q_json.read_text(encoding="utf-8"))
    print(f"train_quadrant.json gerçek görüntü sayısı: {len(q_data['images'])}\n")

# 2. Görev 3 JSON üzerinde seed=42 (%70 / %15 / %15) bölünmesini hesapla
d_json = dentex_root / "quadrant-enumeration-disease" / "train_quadrant_enumeration_disease.json"
data = json.loads(d_json.read_text(encoding="utf-8"))
cats = {c["id"]: c["name"] for c in data.get("categories_3", data.get("categories", []))}

imgs = sorted(data["images"], key=lambda x: x["id"])
random.seed(42)
random.shuffle(imgs)

n = len(imgs)
n_train = int(n * 0.70)
n_val = int(n * 0.15)

train_ids = {img["id"] for img in imgs[:n_train]}
val_ids = {img["id"] for img in imgs[n_train:n_train + n_val]}
test_ids = {img["id"] for img in imgs[n_train + n_val:]}

split_counts = {"train": Counter(), "val": Counter(), "test": Counter()}
for ann in data["annotations"]:
    cid = ann.get("category_id_3", ann.get("category_id"))
    iid = ann["image_id"]
    if iid in train_ids:
        split_counts["train"][cid] += 1
    elif iid in val_ids:
        split_counts["val"][cid] += 1
    elif iid in test_ids:
        split_counts["test"][cid] += 1

print(f"{'Sınıf':<22} {'Eğitim':>8} {'Doğrulama':>10} {'Test':>8} {'Toplam':>8}")
print("-" * 60)
for cid, name in cats.items():
    tr, va, te = split_counts["train"][cid], split_counts["val"][cid], split_counts["test"][cid]
    print(f"{name:<22} {tr:>8} {va:>10} {te:>8} {tr + va + te:>8}")