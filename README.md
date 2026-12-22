# Çapraz Alan Duygu Analizi: IMDb'den Metacritic'e

**Konya Teknik Üniversitesi — Uygulamalı Yapay Zekâ Dersi / Dönem Projesi**

**Proje ekibi:** Oğuzhan Süs, Ahmet Kılıçkaya  
**Proje aşaması:** Faz 2 — Çapraz alan duygu analizi deneyleri

## Projenin Amacı

Bu projede, IMDb film yorumları üzerinde eğitilecek duygu analizi modellerinin daha önce eğitimde kullanılmamış Metacritic video oyunu yorumlarına ne ölçüde genellenebildiği araştırılmaktadır. Amaç, kaynak alan (film) ile hedef alan (oyun) arasındaki dil ve jargon farklılıklarının sınıflandırma performansına etkisini karşılaştırmaktır.

## Veri Setleri

| Veri seti | Kullanım amacı | Kaynak |
| --- | --- | --- |
| IMDb Dataset of 50K Movie Reviews | Kaynak alan: eğitim, doğrulama ve IMDb testi | [Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) / [Stanford](https://ai.stanford.edu/~amaas/data/sentiment/) |
| Metacritic Video Game Comments | Hedef alan: oyun yorumları üzerinde test | [Kaggle](https://www.kaggle.com/datasets/dahlia25/metacritic-video-game-comments) |
| Metacritic Game Info | Oyun türleri ve platform bilgileriyle destekleyici analiz | [Kaggle veri seti](https://www.kaggle.com/datasets/dahlia25/metacritic-video-game-comments) |

Büyük CSV dosyaları depoda tutulmamaktadır; veri setleri kaynak bağlantılarından ayrıca indirilmelidir.

## Faz 1'de Yapılan İşlemler

- Kayıt sayısı, sınıf dağılımı, eksik değerler, tekrarlar ve yorum uzunlukları incelendi.
- IMDb ve Metacritic verileri için dağılım grafikleri oluşturuldu; oyun türleri ayrıca görselleştirildi.
- Metinlerdeki HTML etiketleri ve gereksiz boşluklar temizlendi.
- IMDb'de aynı metne sahip yinelenen yorumlar çıkarıldı ve veriler **%70 eğitim / %15 doğrulama / %15 test** olarak sınıf oranları korunarak ayrıldı.
- Metacritic kullanıcı puanları **0–4: negatif**, **7–10: pozitif** biçiminde etiketlendi; **5–6** puanlı yorumlar nötr kabul edilerek çıkarıldı.
- Metacritic'te boş, tekrarlanan veya aynı oyun/platform/metin için çelişkili etiket taşıyan kayıtlar kontrol edilerek temizlendi.
- Metacritic yorumları yalnızca **hedef alan test verisi** olarak hazırlandı; model eğitiminde kullanılmadı.

## Faz 2'de Eğitilen Modeller

1. TF-IDF + Logistic Regression
2. TF-IDF + Linear SVM (LinearSVC)
3. TF-IDF + Random Forest

Faz 1'de ayrıca önerilen BiLSTM ve DistilBERT bu deneyin kapsamına
alınmamıştır. Üç model, tebligatta izin verilen 3–5 model aralığındadır.
Farklı derin öğrenme yöntemleri gelecekteki çalışma konusudur.

Ortak TF-IDF: 30.000 özellik, unigram/bigram, min_df=2, logaritmik terim
frekansı, L2 normalizasyonu. Sözlük ve IDF değerleri yalnız IMDb eğitim
kümesinden öğrenilir. Tüm modeller IMDb eğitim kümesinde eğitilir;
parametreler IMDb doğrulama macro-F1 ile seçilir. Test kümeleri eğitimde
ve model seçiminde kullanılmaz. Rastgelelik tohumu 42'dir.

## Kurulum ve Çalıştırma

Python 3 ile aşağıdaki adımları uygulayın:

1. Depoyu bilgisayarınıza indirin veya klonlayın.
2. Gerekli paketleri yükleyin:
   ```bash
   pip install -r requirements.txt
   ```
3. İndirilen CSV dosyalarını **`main.py` dosyasıyla aynı klasöre**, aşağıdaki isimlerle yerleştirin:
   ```text
   Uygulamali-Yapay-Zeka-Projesi/
   ├── main.py
   ├── requirements.txt
   ├── README.md
   ├── IMDB Dataset.csv
   ├── metacritic_game_user_comments.csv
   └── metacritic_game_info.csv
   ```
4. Analizi çalıştırın:
   ```bash
   python main.py
   ```

> **Not:** CSV dosyalarını ve kodun oluşturduğu büyük çıktıları GitHub'a eklemeyin. Kodun mevcut sürümü CSV dosyalarını `main.py` ile **aynı klasörde** aramaktadır.

## Üretilen Çıktılar

Program çalıştırıldığında `faz1_ciktilar/` klasörü oluşur. Bu klasörde:

- `imdb_train.csv`, `imdb_val.csv`, `imdb_test.csv`
- `metacritic_hedef_test.csv`
- `rapor_istatistikleri.txt`
- IMDb sınıf dağılımı, Metacritic puan ve sınıf dağılımı, yorum uzunlukları ve oyun türleri için PNG grafikler

bulunur. **`main.py` model eğitmez; Faz 1 veri hazırlığını gerçekleştirir.**

## Faz 2 Eğitim ve Değerlendirme

Faz 1 çıktı CSV'leri oluştuktan sonra:

```bash
python faz2_egitim.py
```

İsteğe bağlı olarak modelleri yerel diske de kaydetmek için:

```bash
python faz2_egitim.py --save-models
```

**Gerçek test sonuçları** (macro-F1 sınıflara eşit ağırlık verir):

| Model | IMDb accuracy | IMDb macro-F1 | Metacritic accuracy | Metacritic macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | %90,68 | %90,68 | %87,38 | %81,02 |
| Linear SVM | %91,17 | %91,17 | %87,05 | %80,70 |
| Random Forest | %84,62 | %84,61 | %85,02 | %76,32 |

IMDb test: 7.437 örnek. Metacritic test: 258.921 örnek (211.082 pozitif,
47.839 negatif). Her örneğe pozitif diyen bir taban çizgisi Metacritic'te
%81,52 doğruluk fakat %44,91 macro-F1 ve %0 negatif recall elde eder.

Faz 2 çıktı klasörü:

- `test_results.csv`: iki test kümesi için accuracy, macro precision,
  macro recall, macro-F1, sınıf bazlı metrikler ve karışıklık sayıları.
- `validation_results.csv`: sekiz parametre denemesinin IMDb doğrulama sonuçları.
- `experiment_config.json`: seçilen model parametreleri, yazılım sürümleri,
  veri büyüklükleri, çakışma kontrolü ve eğitim süreleri.
- `domain_gap.csv`: IMDb ve Metacritic macro-F1 farkı (yüzde puan).
- `positive_baseline.csv`: hep pozitif tahmin eden basit referans.
- `prediction_examples.csv`: başarı/hata örnekleri (ilk 450 karakter).
- Dört PNG karşılaştırma grafiği ve karışıklık matrisleri.

Eğitilen modeller kaydedilirse `faz2_ciktilar/models/` klasöründe bulunur.
Bunlar ve ham veri CSV'leri GitHub'a eklenmez.

**Deney sınırları:** IMDb'nin orijinal film bazlı 25K/25K ayrımı Kaggle CSV
sürümünde korunmadığından stratified %70/%15/%15 ayrımı kullanılmıştır.
Birebir metin çakışmaları bulunmamıştır, ancak anlamsal yakın tekrarlar
ve film bazında çakışmalar değerlendirilmemiştir. Metacritic etiketleri
kullanıcı puanından türetilmiştir ve sınıf dağılımı dengesizdir. Sonuçlar
tek sabit ayrım ve tek rastgelelik tohumu için geçerlidir.
