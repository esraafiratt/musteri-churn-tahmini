"""
Müşteri Ayrılma (Churn) Tahmini - Temel Makine Öğrenmesi Akışı

Amaç:
    Müşterilerin abonelikten ayrılıp ayrılmayacağını (churn) tahmin etmek
    amacıyla temel bir sınıflandırma makine öğrenmesi akışı uygulamaktır.

    Çalışmada sentetik 300 satırlık bir müşteri veri seti kullanılmış;
    veri inceleme, eksik değerlerin giderilmesi, feature engineering,
    kategorik değişkenlerin One-Hot Encoding ile dönüştürülmesi,
    sayısal değişkenlerin ölçeklenmesi ve train/validation/test
    veri ayrımı uygulanmıştır.

    Logistic Regression ve KNN modelleri temel modeller olarak kullanılmış,
    Decision Tree ise bonus model olarak eklenmiştir. Modeller validation
    verisinde F1-score metriğine göre karşılaştırılmış ve seçilen model
    test verisi üzerinde değerlendirilmiştir.

Kullanılan kütüphaneler:
    - NumPy
    - Pandas
    - Scikit-learn

Plan / Program:
    1. Sentetik müşteri veri setinin oluşturulması
    2. Veri setinin temel olarak incelenmesi
    3. Eksik değerlerin kontrol edilmesi
    4. Verinin train, validation ve test kümelerine ayrılması
    5. Eksik değerlerin giderilmesi
    6. Feature engineering ile yeni özniteliklerin oluşturulması
    7. Kategorik değişkenlerin One-Hot Encoding ile dönüştürülmesi
    8. Sayısal değişkenlerin ölçeklenmesi
    9. Logistic Regression ve KNN modellerinin eğitilmesi
    10. Validation sonuçlarına göre modellerin karşılaştırılması
    11. En iyi modelin seçilmesi ve test verisi üzerinde değerlendirilmesi
    12. Accuracy, precision, recall, F1-score ve confusion matrix
        ile sonuçların incelenmesi
    13. Model sonuçlarının kısa şekilde yorumlanması

Çalıştırma:
    pip install -r requirements.txt
    python churn_tahmini.py
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


# ---------------------------------------------------------------------------
# 1. Veri setinin oluşturulması (sentetik)
# ---------------------------------------------------------------------------
def veri_seti_olustur(n=300):
    sehirler = ["Istanbul", "Ankara", "Izmir", "Bursa", "Antalya"]
    uyelik_tipleri = ["Standart", "Premium", "Gold"]

    yas = np.random.randint(18, 70, size=n)
    gelir = np.random.normal(loc=15000, scale=6000, size=n).round(2)
    gelir = np.clip(gelir, 3000, None)
    abonelik_suresi = np.random.randint(1, 60, size=n)  # ay cinsinden
    destek_talebi_sayisi = np.random.poisson(lam=2, size=n)
    sehir = np.random.choice(sehirler, size=n)
    uyelik_tipi = np.random.choice(uyelik_tipleri, size=n, p=[0.5, 0.3, 0.2])

    churn_skoru = (
        -0.03 * abonelik_suresi
        + 0.25 * destek_talebi_sayisi
        - 0.00007 * gelir
        + np.where(uyelik_tipi == "Standart", 0.6, 0.0)
        + np.random.normal(0, 0.7, size=n)
    )
    churn_olasilik = 1 / (1 + np.exp(-churn_skoru))
    churn = (churn_olasilik > 0.5).astype(int)

    df = pd.DataFrame(
        {
            "yas": yas,
            "gelir": gelir,
            "abonelik_suresi": abonelik_suresi,
            "destek_talebi_sayisi": destek_talebi_sayisi,
            "sehir": sehir,
            "uyelik_tipi": uyelik_tipi,
            "churn": churn,
        }
    )

    eksik_index_gelir = np.random.choice(df.index, size=8, replace=False)
    df.loc[eksik_index_gelir, "gelir"] = np.nan
    eksik_index_yas = np.random.choice(df.index, size=5, replace=False)
    df.loc[eksik_index_yas, "yas"] = np.nan

    return df


df = veri_seti_olustur(300)

# ---------------------------------------------------------------------------
# 2. Veri setinin temel incelenmesi
# ---------------------------------------------------------------------------
print("=" * 60)
print("İlk 5 satır:")
print(df.head())
print("\nSatır ve sütun sayısı:", df.shape)
print("\nHedef değişken (churn) dağılımı:")
print(df["churn"].value_counts())
print(df["churn"].value_counts(normalize=True).round(3))

print("\n" + "=" * 60)
print("Eksik değer sayıları (bölünmeden önce, sadece bilgi amaçlı):")
print(df.isna().sum())

# ---------------------------------------------------------------------------
# 3. Öznitelik (X) ve hedef (y) ayrımı
# ---------------------------------------------------------------------------
X = df.drop("churn", axis=1)
y = df["churn"]

# ---------------------------------------------------------------------------
# 4. Train / Validation / Test bölünmesi (stratify ile) — ÖN İŞLEMEDEN ÖNCE
# ---------------------------------------------------------------------------
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=RANDOM_STATE, stratify=y_temp
)

X_train = X_train.copy()
X_val = X_val.copy()
X_test = X_test.copy()

print("\n" + "=" * 60)
print(f"Train boyutu: {X_train.shape}, Validation boyutu: {X_val.shape}, Test boyutu: {X_test.shape}")

# ---------------------------------------------------------------------------
# 5. Eksik değer doldurma — SADECE train'den öğrenilir
# ---------------------------------------------------------------------------
for kolon in ["yas", "gelir"]:
    train_medyan = X_train[kolon].median()
    X_train[kolon] = X_train[kolon].fillna(train_medyan)
    X_val[kolon] = X_val[kolon].fillna(train_medyan)
    X_test[kolon] = X_test[kolon].fillna(train_medyan)

print("\nEksik değer doldurma sonrası kontrol (train/val/test toplamı):")
toplam_eksik = X_train.isna().sum().sum() + X_val.isna().sum().sum() + X_test.isna().sum().sum()
print(toplam_eksik, "adet eksik değer kaldı")


# ---------------------------------------------------------------------------
# 6. Öznitelik üretme (feature engineering) — her sette ayrı ayrı, aynı kurala göre
# ---------------------------------------------------------------------------
def oznitelik_uret(veri):
    veri = veri.copy()
    veri["gelir_grubu"] = pd.cut(
        veri["gelir"], bins=[0, 10000, 20000, np.inf], labels=["dusuk", "orta", "yuksek"]
    )
    veri["destek_talebi_var_mi"] = (veri["destek_talebi_sayisi"] > 0).astype(int)
    veri["abonelik_yili"] = (veri["abonelik_suresi"] / 12).round(2)
    return veri


X_train = oznitelik_uret(X_train)
X_val = oznitelik_uret(X_val)
X_test = oznitelik_uret(X_test)

print("\nÖznitelik üretme sonrası train ilk 5 satır:")
print(X_train.head())

# ---------------------------------------------------------------------------
# 7. Kategorik değişkenlerin One-Hot Encoding ile dönüştürülmesi
# ---------------------------------------------------------------------------
kategorik_kolonlar = ["sehir", "uyelik_tipi", "gelir_grubu"]

X_train_encoded = pd.get_dummies(X_train, columns=kategorik_kolonlar, drop_first=True)
X_val_encoded = pd.get_dummies(X_val, columns=kategorik_kolonlar, drop_first=True)
X_test_encoded = pd.get_dummies(X_test, columns=kategorik_kolonlar, drop_first=True)

X_val_encoded = X_val_encoded.reindex(columns=X_train_encoded.columns, fill_value=0)
X_test_encoded = X_test_encoded.reindex(columns=X_train_encoded.columns, fill_value=0)

# ---------------------------------------------------------------------------
# 8. Sayısal değişkenlerin ölçeklenmesi — scaler SADECE train'e fit edilir
# ---------------------------------------------------------------------------
sayisal_kolonlar = ["yas", "gelir", "abonelik_suresi", "destek_talebi_sayisi", "abonelik_yili"]

scaler = StandardScaler()
X_train_encoded[sayisal_kolonlar] = scaler.fit_transform(X_train_encoded[sayisal_kolonlar])
X_val_encoded[sayisal_kolonlar] = scaler.transform(X_val_encoded[sayisal_kolonlar])
X_test_encoded[sayisal_kolonlar] = scaler.transform(X_test_encoded[sayisal_kolonlar])


# ---------------------------------------------------------------------------
# 9. Model eğitimi ve değerlendirme fonksiyonu
# ---------------------------------------------------------------------------
def metrikleri_hesapla(y_gercek, y_tahmin):
    return {
        "accuracy": accuracy_score(y_gercek, y_tahmin),
        "precision": precision_score(y_gercek, y_tahmin, zero_division=0),
        "recall": recall_score(y_gercek, y_tahmin, zero_division=0),
        "f1": f1_score(y_gercek, y_tahmin, zero_division=0),
    }


modeller = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "KNN": KNeighborsClassifier(n_neighbors=7),
    "Decision Tree (bonus)": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
}

print("\n" + "=" * 60)
print("VALIDATION SONUÇLARI")
print("=" * 60)

val_sonuclar = {}
for isim, model in modeller.items():
    model.fit(X_train_encoded, y_train)
    y_val_tahmin = model.predict(X_val_encoded)
    sonuc = metrikleri_hesapla(y_val, y_val_tahmin)
    val_sonuclar[isim] = sonuc
    print(f"\n{isim}:")
    for metrik, deger in sonuc.items():
        print(f"  {metrik}: {deger:.3f}")

# ---------------------------------------------------------------------------
# 10. Validation sonuçlarına göre en iyi modeli seç (f1-score temel alınarak)
# ---------------------------------------------------------------------------
en_iyi_model_ismi = max(val_sonuclar, key=lambda k: val_sonuclar[k]["f1"])
en_iyi_model = modeller[en_iyi_model_ismi]

print("\n" + "=" * 60)
print(f"Validation f1-score'a göre seçilen model: {en_iyi_model_ismi}")

# ---------------------------------------------------------------------------
# 11. Seçilen modelin test verisiyle değerlendirilmesi
# ---------------------------------------------------------------------------
y_test_tahmin = en_iyi_model.predict(X_test_encoded)
test_sonuc = metrikleri_hesapla(y_test, y_test_tahmin)
conf_matrix = confusion_matrix(y_test, y_test_tahmin)

print("\n" + "=" * 60)
print(f"TEST SONUÇLARI ({en_iyi_model_ismi})")
print("=" * 60)
print(f"Accuracy : {test_sonuc['accuracy']:.3f}")
print(f"Precision: {test_sonuc['precision']:.3f}")
print(f"Recall   : {test_sonuc['recall']:.3f}")
print(f"F1-score : {test_sonuc['f1']:.3f}")
print("\nConfusion Matrix:")
print(conf_matrix)

# ---------------------------------------------------------------------------
# 12. Kısa sonuç yorumu
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 12. Kısa sonuç yorumu
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 12. Kısa sonuç yorumu
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("SONUÇ YORUMU")
print("=" * 60)
print(
    f"""
Validation aşamasında Logistic Regression, KNN ve bonus olarak eklenen
Decision Tree modelleri F1-score metriğine göre karşılaştırılmıştır.

Validation sonuçlarına göre en yüksek F1-score değerini
'{en_iyi_model_ismi}' modeli elde etmiş ve model test aşaması için seçilmiştir.

Seçilen model test verisi üzerinde:
    Accuracy : {test_sonuc['accuracy']:.3f}
    Precision: {test_sonuc['precision']:.3f}
    Recall   : {test_sonuc['recall']:.3f}
    F1-score : {test_sonuc['f1']:.3f}

olarak değerlendirilmiştir.

Test sonuçlarına göre model, müşterilerin abonelikten ayrılma durumlarını
belirli bir başarıyla tahmin edebilmiştir. Confusion Matrix sonuçları da
doğru ve yanlış sınıflandırılan müşterilerin sayısını göstermektedir.

Ön işleme adımlarının yalnızca train verisine fit edilmesi sayesinde
validation ve test verilerinden model eğitimine bilgi sızması önlenmiştir.
"""
)