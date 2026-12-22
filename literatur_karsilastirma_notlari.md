# Faz 2 — Literatür karşılaştırması için doğrulanan sayısal sonuçlar

Aşağıdaki değerler yayımlanmış çalışmaların tablolarından veya sonuç
bölümlerinden alınmıştır. Proje değerleriyle birebir aynı protokol kullanılmadığından
kesin üstünlük iddiasında bulunulmamalıdır.

| Çalışma | Veri / yöntem | Accuracy | Değerlendirme farkı |
|---|---|---:|---|
| Maas vd. (2011), Tablo 2 | IMDb 50K, BoW + lineer SVM | %87,80 | Orijinal 25K/25K split, bnc ağırlıklandırma |
| Maas vd. (2011), Tablo 2 | IMDb 50K, önerilen ek etiketsiz veri + BoW | %88,89 | Orijinal split; harici etiketsiz yorum kullanımı |
| Sarlis ve Maglogiannis (2020), Tablo 3 | IMDb 50K, TF-IDF + LR | %88,00 | 25K eğitim, 25K test; farklı ön işleme |
| Sarlis ve Maglogiannis (2020), Tablo 3 | IMDb 50K, TF-IDF + Linear SVM | %87,52 | 25K eğitim, 25K test; farklı ön işleme |
| Tan vd. (2022), Şekil 3 | Steam + Metacritic, optimize SVC | %91,00 | Oyun alanında eğitim, 3 sınıf, dengeleme; farklı veri ve protokol |
| Bu çalışma | IMDb, TF-IDF + LR | %90,68 | 34.704 eğitim, 7.437 doğrulama, 7.437 test |
| Bu çalışma | IMDb, TF-IDF + Linear SVM | %91,17 | Aynı ayrım |
| Bu çalışma | Metacritic, TF-IDF + LR | %87,38 | Yalnız IMDb'de eğitim; 258.921 ikili hedef test |
| Bu çalışma | Metacritic, TF-IDF + Linear SVM | %87,05 | Yalnız IMDb'de eğitim; 258.921 ikili hedef test |

Sarlis ve Maglogiannis farklı bağlamlara aktarımı da sınamış, TF-IDF + LR
için giyim %84,826, gıda %78,792, otel %82,223, ürün %84,964, iki Twitter
kümesinde %61,008 ve %60,53 doğruluk raporlamıştır. Bizim farkımız oyun
yorumlarının bağımsız hedef alan olması, macro-F1 ve sınıf bazlı hataların
da ölçülmesidir. Bu fark yeni bir algoritma önerisi değildir; deneysel
karşılaştırma katkısıdır.

Kaynaklar (IEEE biçimine uyarlanabilir):

1. A. L. Maas vd., “Learning Word Vectors for Sentiment Analysis,” Proc. ACL-HLT, 2011, pp. 142–150. https://aclanthology.org/P11-1015/ (Tablo 2).
2. S. Sarlis and I. Maglogiannis, “On the Reusability of Sentiment Analysis Datasets in Applications with Dissimilar Contexts,” AIAI 2020, IFIP AICT 583, pp. 409–418, 2020, doi: 10.1007/978-3-030-49161-1_34. https://pmc.ncbi.nlm.nih.gov/articles/PMC7256387/ (Tablo 3).
3. J. Y. Tan, A. S. K. Chow and C. W. Tan, “A Comparative Study of Machine Learning Algorithms for Sentiment Analysis of Game Reviews,” J. Inst. Eng. Malaysia, vol. 82, no. 3, 2022, doi: 10.54552/v82i3.101. https://iemjournal.com.my/iem/article/view/101 (Şekil 3; yayın 2022, dergi sayısı 2021).
