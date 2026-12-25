\# Diabetes Risk ML Pipeline



Pima Indians Diabetes veri seti üzerinde veri sızıntısız (leak-free) uçtan uca ikili sınıflandırma projesi.



\## Proje Yapısı



```text

diabetes-risk-ml-pipeline/

├── data/

│   └── diabetes.csv

├── models/

│   └── best\_model.joblib

├── reports/

│   ├── model\_comparison.csv

│   ├── evaluation\_metrics.json

│   └── figures/

│       ├── hidden\_missing\_zeros.png

│       ├── correlation\_heatmap.png

│       ├── target\_distribution.png

│       ├── model\_cv\_comparison.png

│       ├── roc\_curves.png

│       └── confusion\_matrix.png

├── src/

│   ├── \_\_init\_\_.py

│   ├── data\_prep.py

│   └── train.py

├── predict.py

├── requirements.txt

└── README.md

```



\## Veri Seti ve Uygulanan Mühendislik Adımları



\- \*\*Veri seti özeti:\*\* 768 gözlem, 9 sütun; hedef dağılımı `Outcome = 0` için \*\*500\*\*, `Outcome = 1` için \*\*268\*\*.

\- \*\*Gizli eksik veri temizliği:\*\* Ham veride görünür `NaN` olmamasına rağmen klinik olarak `0` olamayacak 5 sütundaki sıfırlar `NaN` olarak işaretlenir: `Insulin` (374), `SkinThickness` (227), `BloodPressure` (35), `BMI` (11), `Glucose` (5). `Pregnancies` sıfırları geçerli olduğu için korunur.

\- \*\*Sızıntısız Pipeline:\*\* Medyan doldurma (`SimpleImputer`) ve ölçeklendirme (`StandardScaler`) işlemleri yalnızca eğitim katları içinde `scikit-learn` `Pipeline` ile uygulanır.

\- \*\*Doğru model seçimi:\*\* Stratified `%80 / %20` eğitim-test ayrımı ve 10-katlı `StratifiedKFold` ile `ROC-AUC`, `Recall`, `F1`, `Precision` ve `Accuracy` raporlanır. Test setine bakarak seçim yapmamak için en iyi model yalnızca `CV ROC-AUC` skoruna göre belirlenir.

\- \*\*Baz model kıyaslaması:\*\* Sadece 3 özellik (`Glucose`, `BMI`, `Age`) kullanan `LogisticRegression` baz modeli ile 8 özellikli 4 hiperparametre ayarlı model kıyaslanır.



\## Sonuçlar



| Model | Özellik Sayısı | CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |

| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |

| Baz Model (`LogisticRegression`) | 3 | 0.8355 | 0.7078 | — | 0.5185 | 0.5545 | 0.7863 |

| \*\*`LogisticRegression` (Seçilen)\*\* | \*\*8\*\* | \*\*0.8452\*\* | \*\*0.7338\*\* | \*\*0.6032\*\* | \*\*0.7037\*\* | \*\*0.6496\*\* | \*\*0.8124\*\* |

| `SVC` | 8 | 0.8433 | 0.7013 | 0.5909 | 0.4815 | 0.5306 | 0.8137 |

| `RandomForest` | 8 | 0.8404 | 0.7273 | 0.5833 | 0.7778 | 0.6667 | 0.8130 |

| `GradientBoosting` | 8 | 0.8298 | 0.7078 | 0.6047 | 0.4815 | 0.5361 | 0.8099 |



\- \*\*Seçilen en iyi model (CV ROC-AUC):\*\* `LogisticRegression` (`C=10.0`, `class\_weight='balanced'`). Baz modelin CV Accuracy değeri `0.7786` olarak ölçülmüştür.

\- \*\*Kısa yorum:\*\* Sınıf dengesini hesaba katan 8 özellikli `LogisticRegression`, 3 özellikli baz modele kıyasla test `Recall` skorunu `0.5185` seviyesinden `0.7037` seviyesine (+18.5 puan) ve `F1` skorunu `0.5545` seviyesinden `0.6496` seviyesine (+9.5 puan) taşımıştır. Test setinde `RandomForest` daha yüksek `Recall` (`0.7778`) ve `F1` (`0.6667`), `SVC` ise çok yakın bir `ROC-AUC` (`0.8137`) üretse de seçim sızıntısız doğrulama (`CV ROC-AUC`) sonucuna göre yapılmıştır.



\## Kurulum ve Çalıştırma



```bash

python -m venv .venv

.venv\\Scripts\\activate

pip install -r requirements.txt

python -m src.data\_prep

python -m src.train

```



\## Örnek Tahmin Komutları ve Çıktıları



Varsayılan karar eşiği `--threshold 0.50` ile çalıştırılan iki örnek profil (girilmeyen laboratuvar değerleri `Pipeline` içindeki medyan doldurucu tarafından işlenir):



```bash

python predict.py --glucose 95 --bmi 24.0 --age 25

```

\- Tahmin edilen olasılık: \*\*%5.3\*\* — Sınıf (`esik=0.50`): \*\*Düşük risk (0)\*\*



```bash

python predict.py --glucose 165 --bmi 36.5 --age 48

```

\- Tahmin edilen olasılık: \*\*%83.6\*\* — Sınıf (`esik=0.50`): \*\*Yüksek risk (1)\*\*



\## Grafikler



!\[Gizli Eksik Sıfırlar](reports/figures/hidden\_missing\_zeros.png)

!\[Korelasyon Matrisi](reports/figures/correlation\_heatmap.png)

!\[Hedef Dağılımı](reports/figures/target\_distribution.png)

!\[Model Karşılaştırması](reports/figures/model\_cv\_comparison.png)

!\[ROC Eğrileri](reports/figures/roc\_curves.png)

!\[Karışıklık Matrisi](reports/figures/confusion\_matrix.png)



\## Veri Seti ve Uyarı



Kaynak: Pima Indians Diabetes Database (`uciml/pima-indians-diabetes-database`). Bu proje yalnızca veri madenciliği dersi ve portföy amaçlıdır; tıbbi tanı veya klinik karar aracı değildir.

