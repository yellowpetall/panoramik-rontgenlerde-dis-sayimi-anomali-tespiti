# Deney 05 v2: İki Aşamalı Mimari (Düzeltilmiş Görev 2 + Asimetrik Kök Paylı EfficientNet-B2 + ClassWeightedMultiLabelFocalLoss)

## Yapılan Değişiklikler
- **Stage 1 (Kutu Bulma — Düzeltilmiş Sağ-Flip):** `gorev2_best.pt` (`conf=0.30`, `nms_iou=0.45`, Raw görüntü). Hastanın sol çenesi (görüntünün sağ yarısı) yatay aynalanarak 16 sınıflı model yönüyle hizalandı. *(Hatalı sol-yarı flip kullanılan ilk denemede `%44.5` olan anomali yakalama oranı bu düzeltmeyle **`%95.5`** seviyesine çıktı.)*
- **Kırpma (Asimetrik Kök Payı + Dikdörtgen Letterbox):** `upper_1..8` dişlerde üstten, `lower_1..8` dişlerde alttan `%35` kök payı (`pad_crown=%10`, `pad_x=%15`) bırakılarak `256×192` (`H×W`) CLAHE kırpmaları üretildi.
- **Stage 2 (Teşhis — 5 Sınıf, `Healthy` Dahil):** `efficientnet_b2` (`drop_rate=0.4`, `weight_decay=3e-2`, `lr=2e-4`), `ClassWeightedMultiLabelFocalLoss(gamma=2.0, alpha=[0.842, 0.722, 0.880, 0.845, 0.335])`. Eğitim kümesinde yalnızca Stage 1'in kaçırdığı `48` GT kutusu kurtarıldı. En iyi model **Epoch 14**'te seçildi (`val_e2e_mAP50=0.5098`).
- **Sızıntısızlık ve Adil Ölçüm:** `train/val/test` bölünmesi kırpmadan önce ana röntgen bazında (`seed=42`) yapıldı; `val` ve `test` kümelerinde Stage 1'in kaçırdığı kutular uçtan uca `mAP50` hesabında **FN** olarak cezalandırıldı.

## 1) Stage 1 Lokalizasyon Recall @ IoU>=0.50 (Test)
- **Impacted:** 87/89 (%97.8)
- **Caries:** 294/295 (%99.7)
- **Periapical Lesion:** 21/25 (%84.0)
- **Deep Caries:** 90/106 (%84.9)
- **Genel (4 Anomali):** 492/515 (%95.5)

## 2) Test Seti Metrikleri (Aynı 106 Test Görüntüsü — Uçtan Uca ve Stage-2 Ayrı)

| Sınıf / Genel | E2E mAP50 | E2E AP50-95 | Stage-2 PR-AUC | Eşik (Val) | S2 P | S2 R | S2 F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4 Anomali Ortalaması** | **0.469** | **0.273** | **0.490** | - | **0.498** | **0.560** | **0.517** |
| **Impacted** | 0.842 | 0.461 | 0.823 | 0.53 | 0.788 | 0.943 | 0.859 |
| **Caries** | 0.358 | 0.232 | 0.351 | 0.38 | 0.322 | 0.565 | 0.410 |
| **Periapical Lesion** | 0.308 | 0.174 | 0.362 | 0.59 | 0.350 | 0.333 | 0.341 |
| **Deep Caries** | 0.367 | 0.227 | 0.425 | 0.63 | 0.529 | 0.400 | 0.456 |
| **Healthy (Pseudo-Label)** | - | - | 0.969 | 0.35 | 0.895 | 0.972 | 0.932 |

## Çıkarımlar
- **Yüksek Lokalizasyon Tavanı:** Doğru hemisection yönüyle Görev 2 modeli test setindeki anomalilerin `%95.5`'ini yakalayarak 2 aşamalı mimaride güçlü bir tavan sundu (`E2E mAP50`: `0.097` → **`0.469`**).
- **Tek Aşamalı Model ile Kıyas:** Aynı 106 test görüntüsünde `Deney 04` (`YOLOv8m`, `0.552`) bu deneyden **+8,3 puan** daha yüksek uçtan uca `mAP50` üretti. Stage 2'deki `Healthy` baskınlığı (`alpha=0.335`), komşu diş/kemik bağlamının kırpmayla kaybolması ve kısmi etiket gürültüsü `Caries` (`0.358`) ile `Periapical Lesion` (`0.308`) skorlarını sınırladı.
- **Sonraki Adım:** `Deney 04` hattındaki hatalı sol-flip `Healthy` pseudo-label üretimini düzeltip doğrudan `YOLOv8m` içine `ClassWeightedFocalLoss` entegre etmek hedeflenmektedir.