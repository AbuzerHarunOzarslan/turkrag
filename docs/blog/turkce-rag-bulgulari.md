# Türkçe RAG'de ne işe yarıyor? TürkRAG v0.1.0 ve ilk ölçümler

> **Taslak** — yayımlanmadı. Sayılar [bench/FINDINGS.md](https://github.com/AbuzerHarunOzarslan/turkrag/blob/main/bench/FINDINGS.md) ile doğrulandı.

`turkrag` kütüphanesinin v0.1.0 sürümünü PyPI’ye yükledik (`pip install turkrag`). Bu yazı, kütüphanenin neden var olduğunu, nasıl ölçtüğümüzü ve `turkrag-bench` ile elde ettiğimiz bulguları özetler.

## Problem

Mevcut RAG araçları (LangChain, LlamaIndex) İngilizce varsayımlarla inşa edilmiştir. Türkçe sondan eklemeli bir dildir; "kitaplarımızdan" kelimesi standart araçlarda "kitap" ile eşleşmez. Cümle bölücüler "Dr.", "vb.", "10.30" gibi kısaltmalarda cümleyi yanlış keser. İ/ı büyük-küçük harf dönüşümü standart kütüphanelerde bozulur. TR-MTEB embedding modellerini puanlar ancak parçalama (chunking) × kök bulma (stemming) × arama yöntemi × model kombinasyonlarını bir arada ölçen açık bir retrieval benchmark’ı yoktu.

## Yaklaşım

TürkRAG, LangChain veya LlamaIndex’in yerini almaz; onların üzerine Türkçe katman ekler:

*   **Kısaltma farkında cümle bölücü:** "Dr.", "vb.", sayısal ifadelerde kesmez.
*   **Cümleyi asla bölmeyen chunker’lar:** `sentence`, `paragraph`, `window` stratejileri.
*   **Kök bulmalı BM25:** Snowball (Türkçe), Önek/F5, Zemberek entegrasyonu.
*   **Arama:** Vektör, BM25, Hibrit (RRF).
*   **Adaptörler:** LangChain için `TurkishTextSplitter` ve `TurkRAGRetriever`, LlamaIndex için `TurkishNodeParser`.

Ayrıca `turkrag-bench` aracıyla her chunker için 24 arama yapılandırmasını çalıştırıyoruz: 4 kök bulma seçeneğiyle BM25, 4 embedding modeliyle vektör arama ve bunların 16 hibrit birleşimi. 4 chunker ile toplam **96 yapılandırma** eder. Her sonuç dosyası soru başına skorları da sakladığı için herhangi iki satır sonradan istatistiksel olarak karşılaştırılabilir.

## Nasıl Ölçtük

**Veri:** TurHistQuAD (MIT lisanslı, tarih/teknoloji metinleri). 1.024 soru, 1.213 belge. Her soruya 2 ilgili belge (bağlam paragrafı + kısa cevap metni).

**Metrik:** nDCG@10, belge düzeyinde.

**Anlamlılık testi:** Soru başına skorlar üzerinde **eşli bootstrap** (10.000 yeniden örnekleme, sabit tohum). 24 planlı karşılaştırmanın tamamına **Holm-Bonferroni** düzeltmesi. Herkes `turkrag-bench compare A B` komutuyla kendi karşılaştırmasını aynı yöntemle sınayabilir.

**Neden anlamlılık testi?** Liderlik tablosunun ilk sırasında 0.573 ile bir hibrit yapılandırma var. Hemen ardından 0.572, 0.572 ve 0.571 geliyor. Bu kadar yakın skorları sıralamak kolay, ama sıralamanın gerçekten bir şey söyleyip söylemediği belli değil. Aynı 1.024 soruyu iki sisteme birlikte uygulayıp soruları binlerce kez yeniden örnekleyince farkın ne kadar kararlı olduğunu görüyoruz. Çok sayıda karşılaştırma yaptığımızda ise bazı farklar şans eseri "anlamlı" görünür. Holm düzeltmesi bu yanılgıyı sınırlıyor. Bu yüzden aşağıda bir farkı bulgu olarak sunmamız için düzeltilmiş p değerinin 0.05'in altında olmasını şart koştuk.

## Bulgular (Anlamlı Olanlar)

Aşağıdaki farklar Holm düzeltmesinden sonra da istatistiksel olarak anlamlı çıktı (p < 0.05). Tüm aralıklar %95 güven aralığıdır.

| Karşılaştırma | Ortalama Fark (nDCG@10) | %95 GA | Not |
| :--- | :---: | :---: | :--- |
| **Parçalama etkisi (BM25):** Cümle tabanlı (sentence-300-0) vs Bütün belge | **+0.083** | [+0.072, +0.094] | 0.438 → 0.521 |
| **Parçalama etkisi (e5-base Vektör):** Cümle tabanlı vs Bütün belge | **+0.064** | [+0.054, +0.075] | |
| **Kök bulma etkisi (BM25):** 3 kök bulucu × 4 chunker = 12 karşılaştırma | **+0.016 – +0.035** | (Tümü anlamlı) | En büyük: Zemberek +0.030 [+0.021, +0.039] (sentence-300-0) |
| **Model seçimi:** multilingual-e5-base vs bert-base-turkish-nli-stsb | **+0.114** | [+0.101, +0.128] | |
| **Model seçimi:** multilingual-e5-base vs multilingual-e5-small | **+0.015** | [+0.008, +0.022] | |

**Özet:** Parçalama stratejisi tek başına en büyük etkiyi yaratıyor. Kök bulma BM25’te her denediğimiz yapılandırmada anlamlı kazanç sağlıyor. Embedding modeli seçimi vektör aramada belirleyici.

## Fark Çıkmayanlar (Dürüstçe)

Aşağıdaki karşılaştırmalar **Holm-Bonferroni düzeltmesinden sonra anlamlı çıkmadı**. Bazılarında ham p değeri 0.05'in altında olduğu halde fark kanıtlanamadı:

*   **En iyi Hibrit (Zemberek + e5-base, 0.573) vs En iyi Vektör (e5-base, 0.564):** Fark +0.009 [%95 GA: +0.001, +0.016]. Ham p = 0.03, **Holm p = 0.15**. Tek başına bakılırsa "anlamlı" denebilirdi; çoklu karşılaştırma düzeltmesinden sonra fark kanıtlanamıyor.
*   **Zemberek vs Snowball:** +0.009, **Holm p = 0.053**. Çok ince bir fark, istatistiksel güvence yok.
*   **Önek/F5 vs Snowball:** +0.003, **p = 0.52**. Ucuz önek kök bulucu Snowball kadar iyi.
*   **Cümle örtüşmesi (overlap):** +0.002, **p = 0.16**. Katkı yok.
*   **En iyi Vektör (0.564) vs En iyi BM25 (Zemberek, 0.553):** **Holm p = 0.17**. Kök bulmalı BM25 sorgu başına **2.8 ms**; e5-base vektör arama **57 ms (CPU)**. Hız/performans dengesinde BM25 çok güçlü.

## Pratik öneri

Türkçe bir RAG sistemi kuruyorsanız işe cümle tabanlı bir chunker ve kök bulmalı BM25 ile başlayın. Bu kurulum model gerektirmiyor, CPU'da sorgu başına birkaç milisaniyede çalışıyor ve bu veride en iyi vektör aramadan ayırt edilemiyor. Kök bulucu olarak Snowball ya da daha basit önek kök bulucu yeterli. Embedding eklemek isterseniz multilingual-e5 ailesini deneyin; bert-base-turkish-nli-stsb bu görevde belirgin biçimde geride kaldı. Hibrit aramaya geçmeden önce, kendi verinizde gerçekten kazanç sağlayıp sağlamadığını `turkrag-bench compare` ile ölçün.

## Sınırlılıklar

*   Tek veri kümesi (tarih/teknoloji okuma-anlama).
*   Her sorunun iki ilgili belgesinden biri birkaç kelimelik cevap metni; bu kelime eşleşmesini kayırabilir ve mutlak skorları sınırlar.
*   Yalnızca retrieval ölçüldü (LLM cevap kalitesi değil).
*   Dört açık model, CPU üzerinde.
*   BM25 (k1, b) ve RRF parametreleri ayarlanmadı (varsayılanlar kullanıldı).

## Katkıya Davet

Depoda **15 "good first issue"** etiketli görev hazır: kısaltma sözlüğü genişletme, stopword listesi, `MarkdownHeaderChunker`, `bge-m3` ve `turkish-e5-large` modellerini benchmarke ekleme, yeni TR-MTEB veri setleri, dokümantasyon iyileştirmeleri.

En değerli katkı: **Yeni Türkçe veri kümeleri ve modeller**. Bulgularımızın genellenip genellenmediğini yalnızca farklı alanlarda test ederek öğrenebiliriz.

## Kurulum ve Bağlantılar

```bash
pip install turkrag
```

*   **GitHub:** https://github.com/AbuzerHarunOzarslan/turkrag
*   **Dokümantasyon:** https://abuzerharunozarslan.github.io/turkrag/
*   **Bulgular ve tüm sonuçlar:** [bench/FINDINGS.md](https://github.com/AbuzerHarunOzarslan/turkrag/blob/main/bench/FINDINGS.md) · [LEADERBOARD](https://github.com/AbuzerHarunOzarslan/turkrag/blob/main/bench/LEADERBOARD.md)
*   **Veri kümesi:** [mteb/TurHistQuadRetrieval](https://huggingface.co/datasets/mteb/TurHistQuadRetrieval) (MIT)
