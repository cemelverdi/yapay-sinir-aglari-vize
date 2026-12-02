# Yapay Sinir Ağları: Ara Sınav Projesi
## MLP ile Sınıflandırma: EDA, Ön İşleme, Hiperparametre Optimizasyonu ve Nested Cross-Validation

**Öğrenci:** Alicem Elverdi (244329066)  
**Veri:** UCI Bank Marketing, yalnızca `bank-additional.csv` (4.119 gözlem, 20 girdi, ikili hedef `y`)  
**Yazılım:** Python, PyTorch (MLP ve eğitim döngüsü), scikit-learn (Pipeline/ColumnTransformer, CV, metrikler)

---

### 1. Veri
Resmî kaynak: <https://archive.ics.uci.edu/dataset/222/bank+marketing> (DOI: [10.24432/C5K306](https://doi.org/10.24432/C5K306)), lisans CC BY 4.0.

1. `bank+marketing.zip` dosyasını indirin ve içindeki `bank-additional.zip` arşivini açın.
2. `bank-additional/bank-additional.csv` dosyasını bu repodaki `data/` klasörüne koyun.

Dosya atıf yapılarak `data/bank-additional.csv` altında repoda da tutulmaktadır. Daha büyük `bank-additional-full.csv` dosyası **kullanılmamıştır**.

> Moro, S., Rita, P. ve Cortez, P. (2014). *Bank Marketing.* UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

### 2. Kurulum
```bash
git clone https://github.com/cemelverdi/yapay-sinir-aglari-vize.git
cd yapay-sinir-aglari-vize
pip install -r requirements.txt
jupyter notebook
```
**Google Colab:** Notebook'u açıp ilk kod hücresini çalıştırmanız yeterlidir. Hücre, Colab ortamında repoyu klonlar ve paketleri kurar.

### 3. Çalıştırma sırası
| Sıra | Dosya | İçerik |
|---|---|---|
| 0 | `src/make_configs.py` | Arama uzayı, 6 manuel ve 6 otomatik adayın ön kaydı (`configs/`). **Zaten çalıştırılmış ve commit edilmiştir**; yeniden çalıştırılırsa aynı dosyaları üretir |
| 1 | `01_eda.ipynb` | Şema kontrolü, kopya kontrolü, stratified %80/%20 bölünme (`results/dataset_split.csv`), yalnızca development verisinde EDA ve hipotezler |
| 2 | `02_nested_cv.ipynb` | Kat-içi ön işleme, M1–M6 ve R1–R6 aramaları, 3×3 nested CV, referans modeller, tam development inner CV ile nihai seçim |
| 3 | `03_final_test.ipynb` | Nihai model (3 seed), **kilitli etiketsiz test tahminleri** (ayrı commit), ardından test metrikleri, ROC/PR, confusion matrix, bootstrap CI, seed kararlılığı ve hata analizi |

`03_final_test.ipynb`, `results/test_predictions_locked.csv` dosyası git'e commit edilmeden test etiketlerini okumaz (`ysa.load_test_labels()`). Notebook yeniden çalıştırıldığında modeller deterministik olarak yeniden eğitilir ve tahminlerin kilitli dosyayla birebir aynı olduğu doğrulanır. Git geçmişi olmayan bir ortamda (ör. repo zip olarak indirildiyse) kontrol `YSA_SKIP_LOCK_CHECK=1` ortam değişkeniyle atlanabilir. Kilitleme sırası GitHub commit geçmişinde görülebilir.

### 4. Seed politikası
Temel seed = öğrenci numarasının son beş hanesi + 2026 = **29066 + 2026 = 31092**. Alt seed'ler temel seed'e sabit ofsetler eklenerek türetilir (`src/ysa.py → SEEDS`):

| Amaç | Seed |
|---|---|
| Python `random` | 31092 |
| NumPy | 31093 |
| PyTorch ağırlık başlangıcı + mini-batch karıştırma | 31094 |
| %80/%20 stratified test bölünmesi | 31095 |
| Outer StratifiedKFold | 31096 |
| Inner StratifiedKFold (outer kat k için 31097 + k; tam development için 31097 + 100) | 31097 |
| %15 early-stop alt kümesi | 31098 |
| Random search örneklemesi | 31099 |
| Bootstrap | 31100 |
| Nihai kararlılık seed'leri (ilki birincil) | 31094, 32094, 33094 |

Bit düzeyinde tekrarlanabilirlik için `torch.use_deterministic_algorithms(True)` ve `torch.set_num_threads(1)` kullanılır.

### 5. Klasör yapısı
```
README.md, requirements.txt, report.pdf
01_eda.ipynb, 02_nested_cv.ipynb, 03_final_test.ipynb
src/ysa.py            ortak kod: seed, veri, fold-local pipeline, PyTorch MLP, eğitim döngüsü, nested CV, metrikler
src/make_configs.py   arama uzayı ve adayların ön kaydı
configs/              training_settings.json, manual_candidates.json, random_candidates.json, search_space.json
data/                 bank-additional.csv
results/              dataset_split.csv, manual_search_results.csv, random_search_results.csv, outer_cv_results.csv,
                      final_hyperparameters.json, test_predictions_locked.csv, test_metrics.csv,
                      seed_stability_results.csv, test_bootstrap_ci.csv, eğitim geçmişleri (CSV) ...
figures/              raporda kullanılan tüm şekiller (kodla üretilmiştir)
report/               report.tex (XeLaTeX), make_report_assets.py (tablo/şekil/sayıları results/'tan üretir)
models/               nihai MLP ağırlıkları (.pt), ön işleme durumları ve referans modeller (.joblib)
```

### 6. Sistem ve kütüphane sürümleri
Deneyler Linux (x86-64) üzerinde, yalnızca CPU ile, Python 3.13 kullanılarak çalıştırılmıştır. Kütüphane sürümleri `requirements.txt` dosyasında listelenmiştir; her notebook'un ilk hücresi de çalıştığı ortamın sürümlerini yazdırır.

### 7. Sonuç özeti (kodla üretilmiş dosyalardan)
| | AP | ROC-AUC | F1 | Kaynak |
|---|---|---|---|---|
| Outer CV: MLP manuel arama | 0.418 ± 0.045 | 0.753 ± 0.018 | 0.268 ± 0.052 | `results/outer_cv_summary.csv` |
| Outer CV: MLP random arama | 0.405 ± 0.035 | 0.755 ± 0.007 | 0.257 ± 0.027 | 〃 |
| Outer CV: LogisticRegression | 0.420 ± 0.022 | 0.756 ± 0.012 | 0.335 ± 0.036 | 〃 |
| **Test: nihai MLP (R6, birincil seed 31094)** | **0.481** [0.370, 0.589] | **0.783** [0.718, 0.840] | **0.281** [0.172, 0.391] | `results/test_metrics.csv`, `test_bootstrap_ci.csv` |
| Test: MLP 3 seed | 0.470 ± 0.026 | 0.780 ± 0.013 | 0.293 ± 0.046 | `results/seed_stability_results.csv` |
| Test: LogisticRegression | 0.477 | 0.782 | 0.331 | `results/test_metrics.csv` |

Nihai konfigürasyon (tam development inner CV ile seçildi): **R6** (AdamW, gizli katman (16,), ReLU, LR = 5.37e-3, weight decay = 0, batch size = 32, StandardScaler, kırpma yok, ReduceLROnPlateau açık).  
Kilitli tahmin commit'i: *"KİLİT: nihai model (R6, 3 seed; birincil 31094) ..."*. Test metrikleri bu commit'ten sonraki commit'te yer alır.

### 8. Rapor
`report.pdf`: Türkçe bilimsel teknik rapor. Gövde 10 sayfadır; kapak, kaynakça ve ekler buna dahil değildir. Rapordaki bütün tablolar, şekiller ve metinde geçen sayılar `report/make_report_assets.py` tarafından `results/` dosyalarından üretilir. Yeniden üretmek için:
```bash
python report/make_report_assets.py
cd report && xelatex report.tex && xelatex report.tex && cp report.pdf ../report.pdf
```
