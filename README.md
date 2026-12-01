# ML Modelleri İçin Zaman / Bellek / Enerji / Performans Deneyi (BYM303)

Veri seti: **Adult Census Income** (OpenML id 1590). Modeller: Logistic Regression, KNN,
SVM (RBF), Decision Tree, Random Forest. Her model x 4 veri boyutu (%10, %25, %50, %100)
x 5 tekrar (seed 0-4) = 100 koşum. Eğitim (`fit`) ve tahmin (`predict`) ayrı ölçülür.

## Kurulum (PyCharm terminali, Windows)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Çalıştırma
```
python run_experiments.py --quick            # 1-2 dakikalık deneme (Adult, az koşum)
python run_experiments.py --cpu-tdp 125 --idle-w 8   # asıl deney
python run_experiments.py --resume           # yarıda kaldıysa devam
# Daha kararlı süre ölçümü (hibrit P+E çekirdekli Intel işlemciler için):
python run_experiments.py --cpu-tdp 45 --idle-w 5 --pin-cpu 2 --out results/results_pinned.csv
# Ek deney: paralel çalışma (KNN ve RF tüm çekirdekleri kullanır):
python run_experiments.py --cpu-tdp 45 --idle-w 5 --n-jobs -1 --models KNN RandomForest --out results/results_parallel.csv
python plots.py --results results/results.csv
```
Asıl deneyden önce **`--cpu-tdp` değerini kendi işlemcine göre ayarla** (örn. i7-13700K
için 125, i7-13700H için 45). Başlangıçta ekrana CPU adın yazılır.
Tahmini süre: SVM en yavaşıdır (%100 veride koşum başına ~1-2 dk); toplam genelde 20-40 dk.

## Dosyalar
| Dosya | Görevi |
|---|---|
| `data.py` | Veriyi indirir, train/test böler, ön işler, alt örnek verir |
| `measure.py` | Süre, tepe RAM ve tahmini enerjiyi ölçer |
| `run_experiments.py` | Tüm koşumları yapar, `results/results.csv` ve `system_info.json` yazar |
| `plots.py` | Grafikler (PNG+PDF), `summary_table.csv`, `scaling_exponents.csv` |

## Metodoloji notları 
- **Adil karşılaştırma:** aynı sabit test seti (seed 42), aynı ön işleme, aynı donanım,
  tüm modeller tek çekirdekte (`--n-jobs 1`, BLAS iş parçacıkları da sınırlı).
- **Ön işleme** sadece train'e fit edilir ve ölçüme dahil değildir.
- **Alt örnekler** eğitim setinden stratified ve seed'e bağlı; %100'de seed yalnızca
  modelin rastgeleliğini ve ölçüm gürültüsünü değiştirir (std küçük çıkması normal).
- **GPU kullanılmadı** (scikit-learn CPU'da çalışır); RTX 4070 deneye katılmaz.
- **Enerji ölçülmedi, TAHMİN edildi.** Windows'ta Intel RAPL (pyRAPL/pyJoules) yoktur.
  Kullanılan model: `E = P_avg x T`, `P_avg = P_idle + (TDP - P_idle) x CPU_kullanımı + P_RAM`
  (RAM için 3 W / 8 GB, CodeCarbon varsayımı). CPU kullanımı `psutil` ile süreç CPU
  süresinden hesaplanır. Bu model TDP ve idle güç varsayımlarına bağlıdır; raporun
  "limitations" kısmında belirtilmelidir. `--codecarbon` ile CodeCarbon çıktısı da
  çapraz kontrol için `*_energy_cc_j` sütunlarına yazılır (çok kısa koşumlarda güvenilmez).
- **Tepe RAM** sürecin RSS'inin başlangıca göre artışıdır (10 ms örnekleme); çok küçük
  ayırmalar yakalanmayabilir.
- `scaling_exponents.csv`: log-log eğim k, maliyet ~ n^k. Teorik karmaşıklıkla
  (örn. KNN tahmin ~ n, SVM eğitim ~ n^2-n^3, RF eğitim ~ n log n) karşılaştırmak için.