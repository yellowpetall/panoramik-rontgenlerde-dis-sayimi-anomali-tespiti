# Deney 04: Dengelenmiş 5 Sınıf + CLAHE + 1024px + YOLOv8m

## Yapılan Değişiklikler
- **Pseudo-Label Sıkılaştırma ve Seyreltme:** Sınıf ezilmesini (`11.673` *Healthy* vs. `111` *Periapical Lesion*) önlemek için eğitim setinde yalnızca `IoU < 0.15` ve `conf >= 0.60` koşulunu sağlayan yüksek güvenli tahminler seçildi; rastgele seçilen **%25** eğitim görüntüsünde `Healthy` etiketi tutulup kalan %75'inden çıkarılarak toplam `Healthy` kutu sayısı `2.600` seviyesine dengelendi.
- **Kademeli Veri Artırma (Sadece Train):** Yalnızca eğitim (`train`) kümesinde `Periapical Lesion` içeren görüntüler **4x** (orijinal, yatay çevirme, $\gamma=1.12$, yatay çevirme + $\gamma=0.90$), `Impacted` ve `Deep Caries` içeren görüntüler **2x** çoğaltıldı. Doğrulama ve test kümelerine dokunulmadı.
- **Mimari ve Eğitim Ayarları:** `yolov8s.pt` → `yolov8m.pt` (25,9M parametre), `imgsz=1024`, `batch=8`, `cos_lr=True`, `fliplr=0.5` (patoloji yön bağımsız olduğu için açık), `cls=1.2`. En iyi ağırlık **Epoch 9**'da elde edildi (`patience=25` erken durdurma).

## Test Seti Metrikleri (106 Test Görüntüsü, 1.901 Örnek)

| Sınıf / Genel | Precision (P) | Recall (R) | AP50 | AP50-95 |
| :--- | :---: | :---: | :---: | :---: |
| **5 Sınıf Genel (Healthy Dahil)** | **0.471** | **0.639** | **0.590** | **0.405** |
| **4 Anomali Ortalaması (Adil Kıyas)** | **0.370** | **0.728** | **0.552** | **0.375** |
| **Impacted** | 0.615 | 0.978 | 0.854 | 0.530 |
| **Caries** | 0.289 | 0.708 | 0.444 | 0.324 |
| **Periapical Lesion** | 0.235 | 0.680 | 0.504 | 0.379 |
| **Deep Caries** | 0.340 | 0.547 | 0.405 | 0.268 |
| **Healthy (Pseudo-Label)** | 0.876 | 0.280 | 0.744 | 0.522 |

## Çıkarımlar
- **Anomali Tespitinde +7,4 Puan Sıçrama:** 4 anomali sınıfının ortalama `AP50` skoru Deney 03'teki `0.478` seviyesinden **`0.552`**'ye, genel `Recall` değeri ise `0.556`'dan **`0.728`**'e yükseldi.
- **Azınlık Sınıf İyileşmesi:** Kademeli 4x çoğaltma ve CLAHE sayesinde en zayıf sınıf olan `Periapical Lesion` `AP50` skoru `0.272` → **`0.504`** (+23,2 puan), `Caries` `AP50` skoru ise `0.364` → **`0.444`** (+8,0 puan) oldu.
- **Sonraki Adım (Deney 05):** Tek aşamalı tam röntgen tespitinde `Caries` / `Healthy` sınırındaki düşük `Precision` (`0.289`) değerini aşmak için Görev 2 diş kutularının kök payıyla kırpılıp (**Crop**) ayrı bir sınıflandırıcı ile eğitildiği 2 aşamalı mimari test edilecektir.