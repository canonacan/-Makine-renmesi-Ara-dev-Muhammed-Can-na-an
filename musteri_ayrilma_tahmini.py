"""
Musteri Ayrilma (Churn) Tahmini - Temel Makine Ogrenmesi Akisi
================================================================

Amac
----
Bu script, bir e-ticaret/abonelik sirketi icin musteri ayrilma (churn)
tahmini yapan uctan uca basit bir makine ogrenmesi akisini uygular:
veri olusturma/okuma, veri inceleme, eksik deger kontrolu, kategorik
degiskenlerin sayisallastirilmasi, olcekleme, ozellik (feature)
uretimi, train/validation/test bolme ve iki farkli siniflandirma
modelinin (Logistic Regression ve KNN) egitilip karsilastirilmasi.

Kullanilan Kutuphaneler
------------------------
- pandas, numpy      : veri isleme
- scikit-learn        : on isleme, modelleme, degerlendirme metrikleri

Nasil Calistirilir
-------------------
1) Gerekli paketleri kurun:
       pip install -r requirements.txt
2) Scripti calistirin:
       python musteri_ayrilma_tahmini.py
3) Script calisirken:
   - musteri_veri_seti.csv adinda bir veri dosyasi olusturur (yoksa),
   - konsola veri inceleme / on isleme / model karsilastirma / test
     sonuclarini yazdirir.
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
VERI_DOSYASI = "musteri_veri_seti.csv"


# ---------------------------------------------------------------------------
# 1) VERI SETINI HAZIRLAMA
# ---------------------------------------------------------------------------
def veri_seti_olustur(n=400, random_state=RANDOM_STATE):
    """
    Dersle uyumlu, gercekci varsayimlarla sentetik bir musteri churn
    veri seti uretir. Churn olasiligini; dusuk abonelik suresi, yuksek
    destek talebi sayisi ve dusuk gelir gibi faktorlere baglayarak
    veriye anlamli bir yapi kazandiriyorum (tamamen rastgele degil).
    """
    rng = np.random.default_rng(random_state)

    yas = rng.integers(18, 70, size=n)
    gelir = rng.normal(loc=22000, scale=8000, size=n).clip(4000, 60000)
    abonelik_suresi = rng.integers(1, 60, size=n)  # ay cinsinden
    destek_talebi_sayisi = rng.poisson(lam=2.0, size=n)

    sehirler = ["İstanbul", "Ankara", "İzmir", "Bursa", "Antalya"]
    sehir = rng.choice(sehirler, size=n, p=[0.35, 0.2, 0.2, 0.15, 0.1])

    uyelik_tipleri = ["Standart", "Premium", "VIP"]
    uyelik_tipi = rng.choice(uyelik_tipleri, size=n, p=[0.5, 0.35, 0.15])

    # Churn olasiligini birkac degiskene bagli kuruyorum ki modeller
    # anlamli bir sinyal ogrenebilsin.
    churn_skoru = (
        -0.04 * abonelik_suresi
        + 0.30 * destek_talebi_sayisi
        - 0.00004 * gelir
        + rng.normal(0, 1, size=n)
    )
    churn_olasilik = 1 / (1 + np.exp(-churn_skoru))
    # Esik degerini, churn orani makul (yaklasik %25-35) olacak sekilde
    # olasilik dagiliminin ust ceyregine gore belirliyorum.
    esik = np.quantile(churn_olasilik, 0.70)
    churn = (churn_olasilik > esik).astype(int)

    df = pd.DataFrame(
        {
            "yas": yas,
            "gelir": gelir.round(2),
            "abonelik_suresi": abonelik_suresi,
            "destek_talebi_sayisi": destek_talebi_sayisi,
            "sehir": sehir,
            "uyelik_tipi": uyelik_tipi,
            "churn": churn,
        }
    )

    # Gercekci olmasi icin veri setine kucuk bir eksik deger orani
    # bilerek ekliyorum, boylece eksik deger islem adimi anlamli olur.
    eksik_index_gelir = rng.choice(df.index, size=int(n * 0.04), replace=False)
    df.loc[eksik_index_gelir, "gelir"] = np.nan

    eksik_index_destek = rng.choice(df.index, size=int(n * 0.03), replace=False)
    df.loc[eksik_index_destek, "destek_talebi_sayisi"] = np.nan

    return df


def veri_setini_yukle():
    """
    Yerelde musteri_veri_seti.csv varsa onu okur, yoksa sentetik veri
    uretip diske kaydeder. Bu sayede script tekrar calistirildiginda
    ayni veri seti kullanilir.
    """
    import os

    if os.path.exists(VERI_DOSYASI):
        df = pd.read_csv(VERI_DOSYASI)
        print(f"'{VERI_DOSYASI}' bulundu, mevcut veri seti okundu.")
    else:
        df = veri_seti_olustur()
        df.to_csv(VERI_DOSYASI, index=False)
        print(f"Veri seti bulunamadi, {len(df)} satirlik sentetik veri "
              f"uretildi ve '{VERI_DOSYASI}' olarak kaydedildi.")
    return df


# ---------------------------------------------------------------------------
# 2) VERI INCELEME
# ---------------------------------------------------------------------------
def veriyi_incele(df):
    print("\n" + "=" * 70)
    print("VERI INCELEME")
    print("=" * 70)

    print("\nIlk 5 satir:")
    print(df.head())

    print(f"\nSatir sayisi: {df.shape[0]}")
    print(f"Sutun sayisi: {df.shape[1]}")

    print("\nHedef degisken (churn) dagilimi:")
    print(df["churn"].value_counts())
    print("\nHedef degisken yuzde dagilimi:")
    print((df["churn"].value_counts(normalize=True) * 100).round(2))


# ---------------------------------------------------------------------------
# 3) EKSIK DEGER KONTROLU
# ---------------------------------------------------------------------------
def eksik_degerleri_isle(df):
    print("\n" + "=" * 70)
    print("EKSIK DEGER KONTROLU")
    print("=" * 70)

    print("\nDoldurmadan once eksik deger sayilari:")
    print(df.isnull().sum())

    df = df.copy()
    # Sayisal sutunlardaki eksik degerleri medyan ile dolduruyorum;
    # medyan aykiri degerlerden ortalamaya gore daha az etkilenir.
    df["gelir"] = df["gelir"].fillna(df["gelir"].median())
    df["destek_talebi_sayisi"] = df["destek_talebi_sayisi"].fillna(
        df["destek_talebi_sayisi"].median()
    )

    print("\nDoldurduktan sonra eksik deger sayilari:")
    print(df.isnull().sum())

    return df


# ---------------------------------------------------------------------------
# 4) OZELLIK (FEATURE) URETIMI
# ---------------------------------------------------------------------------
def ozellik_uret(df):
    """
    En az bir anlamli yeni ozellik uretmemiz isteniyor. Burada iki
    tane ekliyorum:
      - destek_talebi_var_mi: musterinin hic destek talebi acip
        acmadigini gosteren ikili (binary) bir ozellik.
      - abonelik_yili: ay cinsinden abonelik suresinin yil karsiligi,
        modelin farkli bir olcekte de olsa benzer bilgiyi gormesini
        saglar ve yorumlamayi kolaylastirir.
    """
    df = df.copy()
    df["destek_talebi_var_mi"] = (df["destek_talebi_sayisi"] > 0).astype(int)
    df["abonelik_yili"] = (df["abonelik_suresi"] / 12).round(2)
    return df


# ---------------------------------------------------------------------------
# 5) KATEGORIK DEGISKENLERI SAYISALLASTIRMA
# ---------------------------------------------------------------------------
def kategorik_encode_et(df):
    print("\n" + "=" * 70)
    print("KATEGORIK DEGISKENLERIN ONE-HOT ENCODING ILE DONUSTURULMESI")
    print("=" * 70)

    df_encoded = pd.get_dummies(
        df, columns=["sehir", "uyelik_tipi"], drop_first=True
    )
    print(f"\nEncoding oncesi sutun sayisi: {df.shape[1]}")
    print(f"Encoding sonrasi sutun sayisi: {df_encoded.shape[1]}")
    print("\nYeni sutunlardan bazilari:")
    yeni_sutunlar = [c for c in df_encoded.columns if c not in df.columns]
    print(yeni_sutunlar)

    return df_encoded


# ---------------------------------------------------------------------------
# ANA AKIS
# ---------------------------------------------------------------------------
def main():
    # 1-2) Veri setini hazirla ve incele
    df = veri_setini_yukle()
    veriyi_incele(df)

    # 3) Eksik deger kontrolu
    df = eksik_degerleri_isle(df)

    # 4) Ozellik uretimi (encoding'den once, cunku ham sutunlari kullaniyor)
    df = ozellik_uret(df)

    # 5) Kategorik degiskenleri sayisallastirma
    df = kategorik_encode_et(df)

    # Hedef ve ozellikleri ayirma
    hedef = "churn"
    ozellikler = [c for c in df.columns if c != hedef]

    X = df[ozellikler]
    y = df[hedef]

    # 6) Train / Validation / Test bolme (stratify ile sinif dengesini koruyoruz)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=RANDOM_STATE, stratify=y_temp
    )

    print("\n" + "=" * 70)
    print("TRAIN / VALIDATION / TEST BOLME")
    print("=" * 70)
    print(f"Train boyutu:      {X_train.shape[0]} satir")
    print(f"Validation boyutu: {X_val.shape[0]} satir")
    print(f"Test boyutu:       {X_test.shape[0]} satir")

    # 7) Sayisal degiskenlerde olcekleme
    # Not: Scaler'i SADECE train verisiyle fit ediyoruz, val/test'e sadece
    # transform uyguluyoruz. Boylece veri sizintisi (data leakage) onlenir.
    sayisal_sutunlar = [
        "yas",
        "gelir",
        "abonelik_suresi",
        "destek_talebi_sayisi",
        "abonelik_yili",
    ]

    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_val_scaled = X_val.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[sayisal_sutunlar] = scaler.fit_transform(X_train[sayisal_sutunlar])
    X_val_scaled[sayisal_sutunlar] = scaler.transform(X_val[sayisal_sutunlar])
    X_test_scaled[sayisal_sutunlar] = scaler.transform(X_test[sayisal_sutunlar])

    # 8) Model egitimi: Logistic Regression, KNN ve bonus olarak Decision Tree
    modeller = {
        "Logistic Regression": LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree (bonus)": DecisionTreeClassifier(random_state=RANDOM_STATE, max_depth=5),
    }

    print("\n" + "=" * 70)
    print("VALIDATION SETI UZERINDE MODEL KARSILASTIRMASI")
    print("=" * 70)

    val_sonuclari = {}
    for isim, model in modeller.items():
        model.fit(X_train_scaled, y_train)
        val_tahmin = model.predict(X_val_scaled)

        acc = accuracy_score(y_val, val_tahmin)
        prec = precision_score(y_val, val_tahmin, zero_division=0)
        rec = recall_score(y_val, val_tahmin, zero_division=0)
        f1 = f1_score(y_val, val_tahmin, zero_division=0)

        val_sonuclari[isim] = {
            "model": model,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }

        print(f"\n{isim}:")
        print(f"  Accuracy : {acc:.3f}")
        print(f"  Precision: {prec:.3f}")
        print(f"  Recall   : {rec:.3f}")
        print(f"  F1-score : {f1:.3f}")

    # En iyi modeli validation F1-score'a gore seciyoruz.
    # F1-score'u tercih ediyoruz cunku churn tahmininde hem gercek
    # ayrilan musterileri yakalamak (recall) hem de yanlis alarmlari
    # az tutmak (precision) onemli; F1 bu ikisinin dengesini kurar.
    en_iyi_model_adi = max(val_sonuclari, key=lambda k: val_sonuclari[k]["f1"])
    en_iyi_model = val_sonuclari[en_iyi_model_adi]["model"]

    print(f"\nValidation F1-score'a gore secilen model: {en_iyi_model_adi}")

    # 9-10) Secilen modeli test verisi uzerinde degerlendirme
    print("\n" + "=" * 70)
    print(f"TEST SETI SONUCLARI ({en_iyi_model_adi})")
    print("=" * 70)

    test_tahmin = en_iyi_model.predict(X_test_scaled)

    test_acc = accuracy_score(y_test, test_tahmin)
    test_prec = precision_score(y_test, test_tahmin, zero_division=0)
    test_rec = recall_score(y_test, test_tahmin, zero_division=0)
    test_f1 = f1_score(y_test, test_tahmin, zero_division=0)
    test_cm = confusion_matrix(y_test, test_tahmin)

    print(f"\nAccuracy : {test_acc:.3f}")
    print(f"Precision: {test_prec:.3f}")
    print(f"Recall   : {test_rec:.3f}")
    print(f"F1-score : {test_f1:.3f}")
    print("\nConfusion Matrix:")
    print("             Tahmin: Kalir  Tahmin: Ayrilir")
    print(f"Gercek: Kalir     {test_cm[0][0]:>10}  {test_cm[0][1]:>15}")
    print(f"Gercek: Ayrilir   {test_cm[1][0]:>10}  {test_cm[1][1]:>15}")

    # 11) Kisa yorum
    print("\n" + "=" * 70)
    print("SONUC YORUMU")
    print("=" * 70)

    diger_modeller = [k for k in val_sonuclari if k != en_iyi_model_adi]
    karsilastirma_metni = ", ".join(
        f"{k} (F1={val_sonuclari[k]['f1']:.3f})" for k in diger_modeller
    )

    print(
        f"""
Validation sonuclarina gore en yuksek F1-score'u '{en_iyi_model_adi}' modeli
verdi (F1={val_sonuclari[en_iyi_model_adi]['f1']:.3f}), diger modeller ise
{karsilastirma_metni} degerlerini elde etti. Bu yuzden test degerlendirmesi
icin '{en_iyi_model_adi}' secildi.

Bunun olasi nedeni, veri setindeki churn-oznitelik iliskisinin (abonelik
suresi, destek talebi sayisi ve gelir uzerinden kurulan dogrusala yakin
iliski) Logistic Regression gibi dogrusal modeller icin uygun olmasi ya da
KNN'in olcek ve komsuluk yapisina daha hassas olmasi olabilir. Karar agaci
ise kucuk veri setlerinde ezberlemeye (overfitting) daha yatkin oldugundan
validation performansi diger modellerin gerisinde kalabilir.

Not: Bu veri seti sentetik olarak uretildigi icin sonuclar gercek dunya
verisiyle degisebilir; asil amac akisin dogru kurulmasidir.
"""
    )


if __name__ == "__main__":
    main()
