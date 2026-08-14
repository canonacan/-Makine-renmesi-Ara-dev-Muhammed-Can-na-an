# Müşteri Ayrılma (Churn) Tahmini - Temel Makine Öğrenmesi Akışı

## Projenin Amacı

Bu proje, bir abonelik/e-ticaret şirketi için **müşteri ayrılma (churn) tahmini**
yapan uçtan uca basit bir makine öğrenmesi akışını uygular. Amaç, karmaşık bir
model kurmak değil; veri hazırlama, ön işleme, öznitelik üretme,
train/validation/test bölme, model eğitimi ve değerlendirme adımlarının
doğru ve anlaşılır bir sırayla uygulandığı temiz bir akış ortaya koymaktır.

Veri seti, derste paylaşılan bir müşteri veri seti bulunmadığı için Python
içinde sentetik olarak (400 satır) üretilmiştir. Churn olasılığı; abonelik
süresi, destek talebi sayısı ve gelir gibi değişkenlere bağlı kurulduğu için
veri tamamen rastgele değil, gerçekçi bir yapıya sahiptir.

## Veri Seti

| Sütun | Açıklama |
|---|---|
| yas | Müşterinin yaşı |
| gelir | Aylık gelir (TL) |
| abonelik_suresi | Abonelik süresi (ay) |
| destek_talebi_sayisi | Açılan destek talebi sayısı |
| sehir | Müşterinin şehri |
| uyelik_tipi | Standart / Premium / VIP |
| churn | Hedef değişken: 0 = kalır, 1 = ayrılır |

Script ilk çalıştırıldığında `musteri_veri_seti.csv` dosyasını otomatik
üretir ve diske kaydeder; script tekrar çalıştırıldığında aynı veri seti
üzerinden devam eder.

## Uygulanan Adımlar

1. Veri setini oluşturma / okuma
2. Veri inceleme (ilk satırlar, satır-sütun sayısı, hedef değişken dağılımı)
3. Eksik değer kontrolü ve medyan ile doldurma
4. Yeni öznitelik üretimi (`destek_talebi_var_mi`, `abonelik_yili`)
5. Kategorik değişkenlerin One-Hot Encoding ile sayısallaştırılması
6. Train / Validation / Test bölme (stratify ile sınıf dengesi korunarak)
7. Sayısal değişkenlerde StandardScaler ile ölçekleme (yalnızca train
   verisiyle fit edilip val/test'e transform uygulanarak veri sızıntısı
   önlenmiştir)
8. Üç model eğitimi: Logistic Regression, KNN ve bonus olarak Decision Tree
9. Validation seti üzerinde model karşılaştırması (accuracy, precision,
   recall, F1-score)
10. En iyi modelin (F1-score'a göre) test verisi üzerinde değerlendirilmesi
    ve confusion matrix ile metriklerin yazdırılması

## Nasıl Çalıştırılır

```bash
# 1) Gerekli kütüphaneleri kurun
pip install -r requirements.txt

# 2) Scripti çalıştırın
python musteri_ayrilma_tahmini.py
```

Script konsola veri inceleme çıktılarını, ön işleme adımlarını, validation
karşılaştırmasını, test sonuçlarını ve kısa bir yorum metnini sırasıyla
yazdırır.

## Sonuç Yorumu

Validation sonuçlarına göre üç model içinden en yüksek F1-score'u
**Logistic Regression** verdi (F1 ≈ 0.73), KNN ve Decision Tree ondan daha
düşük performans gösterdi. Bu nedenle test değerlendirmesi Logistic
Regression ile yapıldı ve test setinde de tutarlı, makul bir performans
elde edildi (Accuracy ≈ 0.77, F1 ≈ 0.59).

Logistic Regression'ın öne çıkmasının olası nedeni, churn ile abonelik
süresi / destek talebi sayısı / gelir arasındaki ilişkinin veri üretilirken
doğrusala yakın bir yapıda kurulmuş olması; bu da doğrusal bir model olan
Logistic Regression'ın işine yarıyor. KNN, özellik ölçeklerine ve komşuluk
yapısına daha duyarlı olduğu için bu veri setinde biraz geride kaldı;
Decision Tree ise küçük veri setlerinde ezberlemeye (overfitting) daha
yatkın olduğundan validation performansı diğer modellerin gerisinde kaldı.

Not: Veri seti sentetik olduğu için sayısal sonuçlar veri her üretildiğinde
(rastgelelik nedeniyle) hafifçe değişebilir; script tekrar çalıştırıldığında
`musteri_veri_seti.csv` dosyası zaten varsa aynı veri kullanılacağından
sonuçlar tekrarlanabilir olacaktır.

## Dosya Yapısı

```
.
├── musteri_ayrilma_tahmini.py   # Ana Python dosyası (tüm akış burada)
├── musteri_veri_seti.csv        # Otomatik üretilen veri seti
├── requirements.txt             # Gerekli kütüphaneler
└── README.md                    # Bu dosya
```
