# Müşteri Churn Tahmini

## Proje Hakkında

Bu projede, müşterilerin abonelikten ayrılma durumunu tahmin etmek amacıyla
temel bir makine öğrenmesi sınıflandırma akışı uygulanmıştır.

Veri seti, derste hazır bir müşteri veri seti paylaşılmadığı için Python
kullanılarak sentetik olarak oluşturulmuştur. Çalışmada veri ön işleme,
öznitelik üretimi, train-validation-test ayrımı, model eğitimi ve
sınıflandırma metrikleriyle değerlendirme adımları uygulanmıştır.

## Kullanılan Teknolojiler

- Python
- NumPy
- Pandas
- Scikit-learn

## Veri Seti

Veri seti 300 müşteri kaydından oluşmaktadır.

Temel değişkenler:

- `yas`
- `gelir`
- `abonelik_suresi`
- `destek_talebi_sayisi`
- `sehir`
- `uyelik_tipi`
- `churn`

Hedef değişken `churn` olup:

- `0`: Müşteri aboneliğine devam ediyor
- `1`: Müşteri abonelikten ayrılıyor

Eksik değerler veri setine özellikle eklenmiş ve yalnızca train verisinden
öğrenilen medyan değerler kullanılarak doldurulmuştur.

## Uygulanan İş Akışı

1. Sentetik müşteri veri setinin oluşturulması
2. Temel veri incelemesi
3. Eksik değer kontrolü ve doldurma
4. Train / validation / test ayrımı
5. Öznitelik üretimi
6. One-Hot Encoding
7. Sayısal değişkenlerin ölçeklenmesi
8. Logistic Regression ve KNN modellerinin eğitilmesi
9. Decision Tree modelinin bonus olarak değerlendirilmesi
10. Validation F1-score sonuçlarının karşılaştırılması
11. En yüksek validation F1-score değerine sahip modelin seçilmesi
12. Seçilen modelin test verisi üzerinde değerlendirilmesi

## Model Sonuçları

Validation sonuçları F1-score metriği üzerinden karşılaştırılmıştır.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.867 | 0.667 | 0.667 | 0.667 |
| KNN | 0.867 | 0.714 | 0.556 | 0.625 |
| Decision Tree | 0.867 | 0.667 | 0.667 | 0.667 |

Validation sonuçlarına göre Logistic Regression seçilmiştir.

### Test Sonucu

Seçilen Logistic Regression modeli test verisi üzerinde:

- Accuracy: **0.911**
- Precision: **0.833**
- Recall: **0.625**
- F1-score: **0.714**

Confusion Matrix:

```text
[[36  1]
 [ 3  5]]
```

Test sonuçları, modelin churn sınıflarını genel olarak başarılı şekilde
ayırabildiğini göstermektedir. Bununla birlikte, churn sınıfına ait
recall değerinin 0.625 olması, ayrılacak bazı müşterilerin model
tarafından kaçırıldığını göstermektedir.

## Data Leakage Önlemi

Train, validation ve test kümeleri ön işleme işlemlerinden önce ayrılmıştır.

Eksik değer doldurma ve ölçekleme gibi train verisinden bilgi öğrenen
işlemler yalnızca train verisi üzerinde uygulanmıştır. Validation ve test
verilerine ise öğrenilen değerlerle yalnızca dönüşüm uygulanmıştır.

Bu yaklaşım, validation ve test verilerindeki bilgilerin model eğitimine
sızmasını engellemek amacıyla kullanılmıştır.

## Kurulum

Projeyi çalıştırmak için gerekli paketleri yükleyin:

```bash
pip install -r requirements.txt
```

## Çalıştırma

Projeyi çalıştırmak için:

```bash
python churn_tahmini.py
```

## Proje Dosyaları

```text
.
├── churn_tahmini.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Sonuç

Validation sonuçlarına göre Logistic Regression modeli seçilmiştir.
Model, test verisi üzerinde 0.714 F1-score elde etmiştir. Sonuçlar,
küçük ve sentetik bir veri seti üzerinde temel sınıflandırma akışının
başarılı şekilde uygulanabildiğini göstermektedir.