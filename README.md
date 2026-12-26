# 🦷 Panoramik Röntgenlerde Diş Sayımı ve Anomali Tespiti

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8-111F68)](https://docs.ultralytics.com/)
[![Veri: DENTEX](https://img.shields.io/badge/Veri-DENTEX-2E8B57)](https://zenodo.org/records/7812323)
[![Lisans: MIT](https://img.shields.io/badge/Lisans-MIT-yellow.svg)](LICENSE)

Bu proje, panoramik diş röntgenlerinde çene kadranlarını bulur, dişleri [FDI sistemine](#fdi-numaralandırma-sistemi) göre numaralandırır ve dört hastalık türünü tespit eder. Modeller [DENTEX](https://zenodo.org/records/7812323) veri setiyle eğitilmiştir.

Yıldız Teknik Üniversitesi Bilgisayar Mühendisliği Bölümü, BLM3010 Bilgisayar Projesi (2026) kapsamında geliştirilmiştir.

> **In English:** Quadrant detection, FDI tooth numbering and dental pathology detection on panoramic X-rays, trained on the DENTEX dataset with YOLOv8 and ConvNeXt-Tiny.

## Sonuçlar

| Görev | Yöntem | Hedef (AP50) | Test mAP50 | Test mAP50-95 |
| :--- | :--- | :---: | :---: | :---: |
| **1.** Kadran tespiti | YOLOv8n | 0,65 | **0,995** | 0,712 |
| **2.** Diş tespiti ve FDI numaralandırma | YOLOv8s (yarım çene) + son işlem | 0,65 | **0,889** | 0,549 |
| **3.** Hastalık tespiti (4 sınıf) | 4 × YOLOv8m + ConvNeXt-Tiny | 0,60 | **0,642** | 0,434 |

Üç görevde de hedef skor aşılmıştır. Görev 3 skorunun %95 güven aralığı 0,582–0,713'tür. Alt sınır 0,60'ın altında kaldığı için bu sonuç [sınırlılıklarla](#sınırlılıklar) birlikte okunmalıdır.

## İçindekiler

- [Genel bakış](#genel-bakış)
- [Veri seti](#veri-seti)
- [Görev 1: Kadran tespiti](#görev-1-kadran-tespiti)
- [Görev 2: Diş tespiti ve FDI numaralandırma](#görev-2-diş-tespiti-ve-fdi-numaralandırma)
- [Görev 3: Hastalık tespiti](#görev-3-hastalık-tespiti)
- [Hastalıklı dişlerde kadran ve numara ölçümü](#hastalıklı-dişlerde-kadran-ve-numara-ölçümü)
- [Sınırlılıklar](#sınırlılıklar)
- [Repo yapısı](#repo-yapısı)
- [Kurulum ve çalıştırma](#kurulum-ve-çalıştırma)
- [Kaynaklar](#kaynaklar)
- [Ekip ve lisans](#ekip-ve-lisans)

## Genel bakış

Her görevin kendi modeli vardır. Görev 3, hastalıkları diş diş inceleyebilmek için Görev 2'nin diş tespit modelini de kullanır.

![Üç görevin iş akışı](docs/assets/is_akisi.png)

### FDI numaralandırma sistemi

FDI sisteminde her diş iki rakamla gösterilir. İlk rakam kadranı, ikinci rakam dişin orta hattan arkaya doğru sırasını (1–8) verir. Örneğin 48, sağ alt kadranın sekizinci dişidir. Röntgende hastanın sağ tarafı görüntünün solunda yer alır.

| | Hastanın sağı | Hastanın solu |
| :--- | :---: | :---: |
| **Üst çene** | Kadran 1 (18 … 11) | Kadran 2 (21 … 28) |
| **Alt çene** | Kadran 4 (48 … 41) | Kadran 3 (31 … 38) |

## Veri seti

DENTEX, üç farklı kurumdan toplanan panoramik röntgenlerden oluşur. Her görev için farklı bir etiketli alt küme kullanılmış, veriler görüntü bazında yaklaşık %70 / %15 / %15 oranında bölünmüştür (`seed=42`).

| Alt küme | Görev | Etiketler | Eğitim | Doğrulama | Test | Toplam |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `quadrant` | 1 | Kadran | 485 | 103 | 105 | 693 |
| `quadrant_enumeration` | 2 | Kadran + diş numarası | 443 | 95 | 96 | 634 |
| `quadrant-enumeration-disease` | 3 | Kadran + diş numarası + hastalık | 493 | 106 | 106 | 705 |

Görev 3'ün ilk üç deneyinde bölünme 493 / 105 / 107 şeklindedir. Hastalık sınıfları arasında belirgin bir dengesizlik vardır:

| Sınıf | Türkçe karşılığı | Kutu sayısı | Oran |
| :--- | :--- | :---: | :---: |
| Caries | Çürük | 2.189 | %62,0 |
| Impacted | Gömülü diş | 604 | %17,1 |
| Deep Caries | Derin çürük | 578 | %16,4 |
| Periapical Lesion | Kök ucu lezyonu | 158 | %4,5 |

## Görev 1: Kadran tespiti

YOLOv8n modeli 640 piksel çözünürlükte 10 epoch eğitilmiştir. Sağ ve sol kadranlar karışmasın diye yatay çevirme kapatılmıştır (`fliplr=0.0`).

| Kadran | Precision | Recall | mAP50 | mAP50-95 |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 0,999 | 1,000 | 0,995 | 0,702 |
| 2 | 0,998 | 1,000 | 0,995 | 0,731 |
| 3 | 0,997 | 1,000 | 0,995 | 0,705 |
| 4 | 0,998 | 0,990 | 0,995 | 0,712 |
| **Tümü** | **0,998** | **0,998** | **0,995** | **0,712** |

![Görev 1 tahminleri](docs/assets/gorev1_kadran.png)
<sub>DENTEX doğrulama klasöründeki üç röntgende kadran tahminleri.</sub>

## Görev 2: Diş tespiti ve FDI numaralandırma

**Yarım çene yaklaşımı.** Röntgen, orta hatta %5 örtüşme payıyla ikiye bölünür ve hastanın sol çenesi aynalanır. Böylece iki yarı aynı yöne bakar ve 32 FDI sınıfı 16 sınıfa iner. YOLOv8s bu görüntülerle 20 epoch eğitilmiştir.

**Son işlem.** Yarım çene tahminleri tam röntgende birleştirilirken üç kural uygulanır:

1. Orta hattın öbür tarafında kalan kutuların kadranı düzeltilir (1 ↔ 2, 3 ↔ 4).
2. Aynı çenede IoU değeri 0,30'u veya yatay örtüşmesi %60'ı aşan kutulardan güven skoru yüksek olan bırakılır.
3. Her FDI numarası için tek kutu tutulur.

Aşağıdaki sonuçlar 96 tam panoramik test röntgeninde ölçülmüştür (güven eşiği 0,45):

| Değerlendirme | Son işlem | mAP50 | mAP50-95 | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Sadece tespit | Öncesi | 0,955 | 0,576 | 0,980 | 0,931 | 0,955 |
| Sadece tespit | Sonrası | 0,946 | 0,572 | 0,986 | 0,912 | 0,947 |
| Tespit + FDI | Öncesi | 0,793 | 0,495 | 0,820 | 0,778 | 0,799 |
| **Tespit + FDI** | **Sonrası** | **0,889** | **0,549** | **0,926** | **0,856** | **0,890** |

Son işlem, model yeniden eğitilmeden FDI skorunu yaklaşık 10 puan artırmıştır. Buna karşılık sadece tespit skoru yaklaşık 1 puan düşmüştür. Yarım çene görüntülerinde ölçülen 16 sınıflı mAP50 ise 0,953'tür.

![Son işlem öncesi ve sonrası](docs/assets/gorev2_postprocess.png)
<sub>Solda son işlem öncesi, sağda sonrası. Mor kutular kadranı düzeltilen dişlerdir.</sub>

## Görev 3: Hastalık tespiti

Hedefe altı deneyle ulaşılmıştır. Tablodaki skorlar dört hastalık sınıfının ortalamasıdır.

| Deney | Ne değişti? | Test mAP50 | Ölçüm aracı |
| :---: | :--- | :---: | :--- |
| 1 | YOLOv8n, 640 piksel, ön işleme yok | 0,439 | Ultralytics |
| 2 | YOLOv8s, 1024 piksel, CLAHE kontrast iyileştirme | 0,448 | Ultralytics |
| 3 | Görev 2 modeliyle üretilen sağlıklı diş (*Healthy*) sözde etiketleri | 0,478 | Ultralytics |
| 4 | YOLOv8m, sınıf dengeleme ve nadir sınıflar için veri artırma | 0,552 | Ultralytics |
| 5 | Dört YOLOv8m modeli, TTA ve WBF ile kutu birleştirme | 0,622 | pycocotools |
| **6** | **Deney 5 + ConvNeXt-Tiny ile yeniden skorlama** | **0,642** | pycocotools |

> [!NOTE]
> İlk dört deney ile son iki deney farklı araçlarla ölçüldüğü için 0,552 ile 0,622 doğrudan karşılaştırılamaz. İki aracın da kullanıldığı modellerde Ultralytics yaklaşık 3 puan daha yüksek sonuç vermiştir.

**Nihai yöntem (Deney 6)**

1. Dört YOLOv8m modeli röntgendeki hastalıkları bulur. Tahminler TTA ile üretilir ve WBF ile birleştirilir.
2. Görev 2 modeli dişleri bulur, her diş kırpılır ve ConvNeXt-Tiny o dişteki hastalıkların olasılığını hesaplar.
3. Her hastalık kutusunun skoru, eşleştiği dişin olasılığıyla güncellenir: `yeni skor = tespit^0,75 × sınıflandırıcı^0,25`

Yöntem ve ayar seçimleri doğrulama kümesinde yapılmıştır.

| Sınıf | Deney 5 AP50 | Deney 6 AP50 |
| :--- | :---: | :---: |
| Gömülü diş | 0,877 | 0,871 |
| Çürük | 0,511 | 0,532 |
| Derin çürük | 0,547 | 0,583 |
| Kök ucu lezyonu | 0,554 | 0,583 |
| **Ortalama** | **0,622** | **0,642** |

Deney 6'nın 0,020'lik katkısının %95 güven aralığı 0,002–0,039'dur (2000 bootstrap örneği).

![Görev 3 tahminleri](docs/assets/gorev3_deney6.png)
<sub>Solda uzman etiketleri, sağda Deney 6 tahminleri. Model beş hastalığın beşini de bulmuş, etiketlerde olmayan dört çürük kutusu da eklemiştir.</sub>

## Hastalıklı dişlerde kadran ve numara ölçümü

Görev 1 ve 2 kendi alt kümelerinde ölçülmüştür. Ek olarak kadran ve numara, Görev 3'ün 106 test röntgenindeki hastalıklı dişlerde de değerlendirilmiştir. Burada kadran bilgisi Görev 2 modelinden gelir.

**Etiketli 505 hastalıklı dişte numaralandırma:** Görev 2 modeli dişlerin %88,3'ünü bulmuştur. Bulduğu dişlerin %96,0'ına doğru FDI numarasını vermiştir.

**Uçtan uca skorlar:** Bu ölçümde hastalıklı dişin bulunamaması da skoru düşürür.

| Ölçüm | AP50 | %95 güven aralığı | AP50-95 |
| :--- | :---: | :---: | :---: |
| Kadran | 0,719 | 0,675–0,767 | 0,496 |
| Diş numarası | 0,454 | 0,395–0,562 | 0,313 |
| Hastalık | 0,642 | 0,582–0,713 | 0,434 |
| Hastalık + doğru FDI numarası | 0,453 | 0,388–0,538 | 0,313 |

## Sınırlılıklar

- **Resmi test kümesi kullanılmamıştır.** Sonuçlar, etiketli verilerden ayrılan test bölümlerine aittir ve DENTEX yarışma skorlarıyla doğrudan karşılaştırılamaz.
- **Görev 3'ün test kümesi küçüktür.** Kök ucu lezyonu için yalnızca 25 test kutusu vardır.
- **Alt kümeler arasında ortak röntgenler vardır.** Görev 3'ün 106 test röntgeninden 38'i, Görev 2 modelinin eğitim veya doğrulama verisinde de yer alır. Bu 38 röntgen çıkarıldığında kalan 68 röntgende hastalık mAP50 değeri 0,669'dur (%95 GA: 0,598–0,743).
- **Sözde etiketlerin bir bölümü eksiktir.** Deney 4 ve 5'te Görev 2 modeli ters aynalama yönüyle çalıştırıldığı için dişlerin yaklaşık yarısı bulunamamıştır. Hata Deney 6'nın diş tespitinde düzeltilmiş, ancak Deney 5 modelleri yeniden eğitilmemiştir.
- **Hasta bilgisi yoktur.** Bölünme görüntü bazında yapılmıştır. Aynı hastaya ait farklı röntgenlerin ayrı bölümlere düşüp düşmediği bilinmemektedir.

> [!WARNING]
> Bu proje eğitim ve araştırma amaçlıdır. Klinik tanı için kullanılmamalıdır.

## Repo yapısı

```text
.
├── README.md
├── LICENSE
├── docs/assets/                                   # README görselleri
└── görevler/
    ├── gorev1.ipynb                               # Kadran tespiti
    ├── gorev2.ipynb                               # Diş tespiti, FDI numaralandırma, son işlem
    ├── veriseti.py                                # Veri bölünmesi ve sınıf sayıları
    └── gorev3/
        ├── gorev3_veri_kesfi.py                   # Hastalık verisinin incelenmesi
        ├── 01_brute_force_baseline_yolov8n/       # Deney 1
        ├── 02_clahe_1024_yolov8s/                 # Deney 2
        ├── 03_healthy_class/                      # Deney 3
        ├── 04_balanced_5class_yolov8m/            # Deney 4
        ├── gorev3_exp05_…_addition (3).ipynb      # Deney 5
        └── gorev3_exp06_…_olcumu (1).ipynb        # Deney 6 ve hastalıklı dişlerde ölçüm
```

| Çalışma | Dosya |
| :--- | :--- |
| Görev 1 | [gorev1.ipynb](görevler/gorev1.ipynb) |
| Görev 2 | [gorev2.ipynb](görevler/gorev2.ipynb) |
| Görev 3, Deney 1 | [Notebook](görevler/gorev3/01_brute_force_baseline_yolov8n/gorev3_baseline.ipynb) · [Notlar](görevler/gorev3/01_brute_force_baseline_yolov8n/README.md) |
| Görev 3, Deney 2 | [Notebook](görevler/gorev3/02_clahe_1024_yolov8s/gorev3_exp02_clahe1024.ipynb) · [Notlar](görevler/gorev3/02_clahe_1024_yolov8s/README.md) |
| Görev 3, Deney 3 | [Notebook](görevler/gorev3/03_healthy_class/gorev3_exp03_healthy.ipynb) · [Notlar](görevler/gorev3/03_healthy_class/README.md) |
| Görev 3, Deney 4 | [Notebook](görevler/gorev3/04_balanced_5class_yolov8m/gorev3_exp04_balanced.ipynb) · [Notlar](görevler/gorev3/04_balanced_5class_yolov8m/README.md) |
| Görev 3, Deney 5 | [Notebook](<görevler/gorev3/gorev3_exp05_ablation_tta_ensemble_addition (3).ipynb>) |
| Görev 3, Deney 6 | [Notebook](<görevler/gorev3/gorev3_exp06_kadran_numara_olcumu (1).ipynb>) |

## Kurulum ve çalıştırma

Notebook'lar Google Colab'da T4 ve L4 GPU ile çalıştırılmıştır. Veri seti ve eğitilmiş ağırlıklar repoda yer almaz.

### 1. Veriyi hazırlayın

[Zenodo](https://zenodo.org/records/7812323) sayfasından `training_data.zip` dosyasını (10,9 GB) indirin ve Google Drive'ı şu şekilde düzenleyin:

```text
MyDrive/
├── quadrant-enumeration-disease.zip            # Deney 5–6
├── best.pt.zip                                 # Görev 2 ağırlığı (Deney 5–6)
└── training_data/
    ├── quadrant/                               # Görev 1
    │   ├── train_quadrant.json
    │   └── xrays/
    ├── quadrant_enumeration/                   # Görev 2
    │   ├── train_quadrant_enumeration.json
    │   └── xrays/
    ├── quadrant-enumeration-disease.zip        # Deney 1–4
    └── gorev2_best.pt.zip                      # Görev 2 ağırlığı (Deney 3–4)
```

`quadrant-enumeration-disease.zip`, aynı adlı veri klasörünün sıkıştırılmış halidir. `best.pt.zip` ve `gorev2_best.pt.zip` aynı ağırlık dosyasıdır ve Görev 2 eğitildikten sonra oluşturulur.

### 2. Kütüphaneleri kurun

Notebook'lar gerekli paketleri kendileri kurar. Yerel ortam için:

```bash
git clone https://github.com/yellowpetall/panoramik-rontgenlerde-dis-sayimi-anomali-tespiti.git
cd panoramik-rontgenlerde-dis-sayimi-anomali-tespiti
pip install ultralytics opencv-python matplotlib pandas scikit-learn ensemble-boxes pycocotools timm
```

Görev 1 ve 2 notebook'ları yerel ortamı otomatik algılar. Görev 3 notebook'ları Colab ve Google Drive gerektirir.

### 3. Notebook'ları sırayla çalıştırın

1. **`gorev1.ipynb`** bağımsız çalışır. Test hücresindeki `weights_path` değerini kendi eğitim klasörünüze göre güncelleyin.
2. **`gorev2.ipynb`** diş tespit modelini eğitir. Oluşan `best.pt` dosyasını yukarıdaki iki adla Drive'a koyun.
3. **Görev 3, Deney 1–4** birbirinden bağımsızdır. Deney 3 ve 4, Görev 2 ağırlığını kullanır.
4. **Görev 3, Deney 5** YOLOv8m modellerini eğitir ve `MyDrive/dentex_q3_outputs/` klasörüne kaydeder.
5. **Görev 3, Deney 6** Deney 5'in çıktılarını kullanır, bu yüzden en son çalıştırılmalıdır.

## Kaynaklar

- Hamamci ve ark. (2023). [Diffusion-Based Hierarchical Multi-Label Object Detection to Analyze Panoramic Dental X-rays](https://arxiv.org/abs/2303.06500).
- Hamamci ve ark. (2023). [DENTEX: Dental Enumeration and Tooth Pathosis Detection Benchmark for Panoramic X-ray](https://arxiv.org/abs/2305.19112).
- [DENTEX veri seti](https://zenodo.org/records/7812323), Zenodo.
- [Ultralytics YOLOv8](https://docs.ultralytics.com/)
- Solovyev ve ark. (2021). [Weighted Boxes Fusion](https://arxiv.org/abs/1910.13302).
- Liu ve ark. (2022). [A ConvNet for the 2020s (ConvNeXt)](https://arxiv.org/abs/2201.03545).

## Ekip ve lisans

**Geliştiriciler:** Sena Zeynep Yamak, Ceyda Tolunay  
**Danışman:** Prof. Dr. Songül Varlı

Kod [MIT lisansı](LICENSE) ile paylaşılmaktadır. DENTEX veri seti Zenodo'da CC BY 4.0 lisansıyla yayımlanmıştır. Bu sayfadaki röntgen görselleri DENTEX'ten alınmış ve üzerlerine kutular çizilmiştir.
