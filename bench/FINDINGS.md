# Bulgular / Findings — TürkRAG v0.1.0

Bu sayfada [LEADERBOARD](LEADERBOARD.md) satırları arasındaki hangi farkların gerçek, hangilerinin gürültü olduğu sınanıyor. *This page tests which differences between [LEADERBOARD](LEADERBOARD.md) rows are real and which are noise.*

## Yöntem / Method

- **Veri / Data:** TurHistQuAD; 1.024 soru, 1.213 belge. Her sorunun 2 ilgili belgesi var: bağlam paragrafı ve kısa cevap metni. Puanlama belge düzeyinde (max-pooling). *1,024 queries, 1,213 documents, 2 relevant documents per query, document-level scoring.*
- **Metrik / Metric:** soru başına nDCG@10. *Per-query nDCG@10.*
- **Test:** eşli bootstrap. Sorular yerine konarak 10.000 kez yeniden örneklenir ve iki sistem aynı örnekle değerlendirilir. %95 güven aralığı yüzdelik yöntemiyle, iki yönlü p değeri kaydırma (shift) yöntemiyle bulunur. Tohum sabittir (`20261130`). *Paired bootstrap over queries, 10,000 resamples, percentile 95% CI, two-sided shift p-value, fixed seed.*
- **Çoklu karşılaştırma / Multiple comparisons:** aşağıdaki 24 karşılaştırmanın hepsi tek bir aile olarak Holm-Bonferroni ile düzeltildi. **"Anlamlı" demek, düzeltilmiş p < 0.05 demektir.** *All 24 comparisons are Holm-corrected as one family; "significant" means Holm-adjusted p < 0.05.*
- **Yeniden üretmek / Reproduce:** `python bench/findings.py` ya da tek bir çift için `turkrag-bench compare A B`. *Or `turkrag-bench compare A B` for a single pair.*

p = 0.0001 değeri, 10.000 örnekle ulaşılabilen en küçük değerdir (1/10.001). *p = 0.0001 is the floor for 10,000 resamples.*

## Tablo / Table

| Karşılaştırma / Comparison | A | B | A − B | %95 GA / 95% CI | p | p (Holm) | Sonuç |
|---|---:|---:|---:|---|---:|---:|---|
| BM25 snowball vs none — none | 0.4575 | 0.4377 | +0.0198 | [+0.0116, +0.0282] | 0.0001 | 0.0024 | **anlamlı / significant** |
| BM25 zemberek vs none — none | 0.4725 | 0.4377 | +0.0348 | [+0.0254, +0.0443] | 0.0001 | 0.0024 | **anlamlı / significant** |
| BM25 prefix vs none — none | 0.4594 | 0.4377 | +0.0217 | [+0.0127, +0.0307] | 0.0001 | 0.0024 | **anlamlı / significant** |
| BM25 snowball vs none — sentence-300-0 | 0.5413 | 0.5207 | +0.0206 | [+0.0127, +0.0286] | 0.0001 | 0.0024 | **anlamlı / significant** |
| BM25 zemberek vs none — sentence-300-0 | 0.5508 | 0.5207 | +0.0300 | [+0.0214, +0.0388] | 0.0001 | 0.0024 | **anlamlı / significant** |
| BM25 prefix vs none — sentence-300-0 | 0.5438 | 0.5207 | +0.0231 | [+0.0148, +0.0313] | 0.0001 | 0.0024 | **anlamlı / significant** |
| BM25 snowball vs none — sentence-300-1 | 0.5429 | 0.5232 | +0.0197 | [+0.0122, +0.0272] | 0.0001 | 0.0024 | **anlamlı / significant** |
| BM25 zemberek vs none — sentence-300-1 | 0.5530 | 0.5232 | +0.0298 | [+0.0213, +0.0383] | 0.0001 | 0.0024 | **anlamlı / significant** |
| BM25 prefix vs none — sentence-300-1 | 0.5460 | 0.5232 | +0.0228 | [+0.0146, +0.0310] | 0.0002 | 0.0024 | **anlamlı / significant** |
| BM25 snowball vs none — window-2-1 | 0.5387 | 0.5223 | +0.0164 | [+0.0088, +0.0241] | 0.0004 | 0.0032 | **anlamlı / significant** |
| BM25 zemberek vs none — window-2-1 | 0.5474 | 0.5223 | +0.0251 | [+0.0165, +0.0336] | 0.0001 | 0.0024 | **anlamlı / significant** |
| BM25 prefix vs none — window-2-1 | 0.5456 | 0.5223 | +0.0233 | [+0.0149, +0.0316] | 0.0002 | 0.0024 | **anlamlı / significant** |
| BM25 (none) sentence-300-0 vs none | 0.5207 | 0.4377 | +0.0831 | [+0.0719, +0.0942] | 0.0001 | 0.0024 | **anlamlı / significant** |
| BM25 (snowball) sentence-300-0 vs none | 0.5413 | 0.4575 | +0.0838 | [+0.0728, +0.0951] | 0.0001 | 0.0024 | **anlamlı / significant** |
| vector (multilingual-e5-base) sentence-300-0 vs none | 0.5643 | 0.5002 | +0.0641 | [+0.0538, +0.0747] | 0.0001 | 0.0024 | **anlamlı / significant** |
| best hybrid vs best vector | 0.5730 | 0.5643 | +0.0086 | [+0.0008, +0.0164] | 0.0300 | 0.1500 | fark yok / no difference |
| vector e5-base vs bert-base-turkish-nli-stsb (sentence-300-0) | 0.5643 | 0.4499 | +0.1144 | [+0.1013, +0.1282] | 0.0001 | 0.0024 | **anlamlı / significant** |
| best hybrid vs same config with e5-small | 0.5730 | 0.5662 | +0.0068 | [+0.0019, +0.0118] | 0.0075 | 0.0525 | fark yok / no difference |
| BM25 zemberek vs snowball — sentence-300-0 | 0.5508 | 0.5413 | +0.0094 | [+0.0025, +0.0166] | 0.0083 | 0.0525 | fark yok / no difference |
| BM25 prefix vs snowball — sentence-300-0 | 0.5438 | 0.5413 | +0.0025 | [-0.0050, +0.0103] | 0.5169 | 0.5169 | fark yok / no difference |
| BM25 (zemberek) sentence-300-1 vs sentence-300-0 | 0.5530 | 0.5508 | +0.0022 | [-0.0008, +0.0054] | 0.1615 | 0.3230 | fark yok / no difference |
| vector (multilingual-e5-base) window-2-1 vs sentence-300-0 | 0.5587 | 0.5643 | -0.0057 | [-0.0113, -0.0001] | 0.0462 | 0.1728 | fark yok / no difference |
| vector e5-base vs e5-small (sentence-300-0) | 0.5643 | 0.5494 | +0.0149 | [+0.0079, +0.0220] | 0.0001 | 0.0024 | **anlamlı / significant** |
| best vector vs best BM25 | 0.5643 | 0.5530 | +0.0114 | [+0.0003, +0.0224] | 0.0432 | 0.1728 | fark yok / no difference |

"A" ve "B" ortalama nDCG@10 değerleri, "A − B" ise farkıdır. "— none" gibi bir ek, karşılaştırmanın hangi chunker'da yapıldığını gösterir. *"A"/"B" are mean nDCG@10; a suffix such as "— none" names the chunker the comparison was run on.*

## Türkçe özet

**Anlamlı bulgular** (Holm-düzeltmeli p < 0.05):

1. **Kök bulma BM25'i her zaman iyileştiriyor.** Dört chunker'ın hepsinde, Snowball, Zemberek ve önek (F5) kök bulucularının üçü de kök bulmasız BM25'ten iyi. Bu 12 karşılaştırmanın 12'si anlamlı. Kazanç +0.016 ile +0.035 nDCG@10 arasında. En büyük kazanç Zemberek'te: sentence-300-0'da +0.030 (GA [+0.021, +0.039]).
2. **Belgeyi parçalamak, bütün belgeyi indekslemekten belirgin biçimde iyi.** sentence-300-0, parçalamasız indekse göre BM25'te +0.083 (GA [+0.072, +0.094]), e5-base ile vektör aramada +0.064 (GA [+0.054, +0.075]) kazandırıyor. Bu, en büyük ve en tutarlı etki.
3. **Model seçimi önemli.** sentence-300-0'da multilingual-e5-base, bert-base-turkish-nli-stsb'den +0.114 (GA [+0.101, +0.128]) ve multilingual-e5-small'dan +0.015 (GA [+0.008, +0.022]) daha iyi. Türkçe NLI/STS üzerinde eğitilmiş BERT, soru-paragraf aramasında çok dilli E5'in gerisinde kalıyor.

**Fark yok** (düzeltmeden sonra anlamlı değil):

- **Kök bulucular arasında:** Zemberek ile Snowball arasında (+0.009, ham p = 0.008, Holm p = 0.053) ve önek ile Snowball arasında (+0.003, p = 0.52) fark yok. Zemberek'in üstünlüğü sınırda; bu veriyle kanıtlanamıyor. Ucuz önek kök bulucu, Snowball kadar iyi.
- **Chunker'lar arasında:** cümle örtüşmesinin katkısı yok: BM25'te sentence-300-1 ile sentence-300-0 arasında +0.002 (p = 0.16). Vektör aramada window-2-1 ile sentence-300-0 arasındaki −0.006 fark da düzeltmeden sonra anlamlı değil. Hangi cümle tabanlı chunker'ın kullanıldığı, chunker kullanmak kadar önemli değil.
- **Hibrit ile en iyi vektör arasında:** en iyi hibrit (zemberek + e5-base, window-2-1; 0.573) en iyi vektör aramadan (0.564) +0.009 yukarıda. Ham p = 0.03, ancak Holm düzeltmesinden sonra p = 0.15. **Hibritin daha iyi olduğu bu veriyle kanıtlanamıyor.**
- **En iyi vektör ile en iyi BM25 arasında:** 0.564'e karşı 0.553, Holm p = 0.17. İyi kök bulmalı BM25, çok dilli bir embedding modeliyle aynı düzeyde ve çok daha hızlı.
- **Hibrit içinde e5-base ile e5-small arasında:** +0.007, Holm p = 0.053. Hibrit aramada küçük model neredeyse aynı sonucu, yarı gecikmeyle veriyor.

**Pratik öneri:** cümle tabanlı chunker kullanın ve BM25'i kök bulmayla çalıştırın (Snowball ya da önek). Bu, modelsiz en ucuz güçlü başlangıç noktası. Embedding modeli eklemek istiyorsanız multilingual-e5 ailesini seçin.

## English summary

**Significant findings** (Holm-adjusted p < 0.05):

1. **Stemming always helps BM25.** All three stemmers (Snowball, Zemberek, prefix/F5) beat no stemming on every one of the four chunkers: 12 of 12 comparisons are significant, with gains of +0.016 to +0.035 nDCG@10. Zemberek gains the most, e.g. +0.030 (CI [+0.021, +0.039]) on sentence-300-0.
2. **Chunking beats indexing whole documents by a wide margin.** sentence-300-0 adds +0.083 (CI [+0.072, +0.094]) for BM25 and +0.064 (CI [+0.054, +0.075]) for vector search with e5-base. This is the largest and most consistent effect.
3. **The model matters.** On sentence-300-0, multilingual-e5-base beats bert-base-turkish-nli-stsb by +0.114 (CI [+0.101, +0.128]) and multilingual-e5-small by +0.015 (CI [+0.008, +0.022]).

**No difference** (not significant after correction):

- **Between stemmers:** Zemberek vs Snowball (+0.009, raw p = 0.008, Holm p = 0.053) and prefix vs Snowball (+0.003, p = 0.52). The cheap prefix stemmer is as good as Snowball.
- **Between chunkers:** sentence overlap does not help (BM25 sentence-300-1 vs sentence-300-0: +0.002, p = 0.16), and window-2-1 vs sentence-300-0 for vector search is not significant either.
- **Hybrid vs best vector:** the best hybrid (0.573) is +0.009 above the best vector run (0.564). Raw p = 0.03 but Holm p = 0.15, **so these data do not show that hybrid is better.**
- **Best vector vs best BM25:** 0.564 vs 0.553, Holm p = 0.17. Well-stemmed BM25 is on par with a multilingual embedding model and much faster.
- **e5-base vs e5-small inside hybrid:** +0.007, Holm p = 0.053.

**Practical advice:** use a sentence-based chunker and BM25 with stemming (Snowball or prefix). It is the cheapest strong baseline and needs no model. If you add embeddings, pick the multilingual-e5 family.

## Sınırlılıklar / Limitations

- **Tek veri kümesi.** Bütün sonuçlar TurHistQuAD'dan geliyor: tarih ve teknoloji metinleri, okuma-anlama soruları. Başka alanlarda (hukuk, sağlık, müşteri destek) sonuçlar farklı olabilir. *Single dataset (history/technology reading comprehension); other domains may differ.*
- **Kısa cevap belgeleri.** Her sorunun iki ilgili belgesinden biri birkaç kelimelik cevap metni. Bu, kelime eşleşmesine dayalı yöntemleri (BM25) kayırabilir ve mutlak nDCG değerlerini düşürür. *One of the two relevant documents per query is a few-word answer string, which can favour lexical matching and caps absolute scores.*
- **Yalnızca retrieval.** Cevap üretme (LLM) kalitesi ölçülmedi. *Retrieval only; generation quality is not measured.*
- **Sınırlı model listesi.** Dört açık embedding modeli denendi, hepsi CPU üzerinde. Daha büyük modeller ve yeniden sıralayıcılar (reranker) test edilmedi. *Four open embedding models on CPU; no large models or rerankers.*
- **Varsayılan parametreler.** BM25 (k1, b) ve RRF (k = 60) ayarlanmadı. *Default BM25 and RRF parameters, no tuning.*

Yeni veri kümesi ve model katkıları çok değerli: [CONTRIBUTING.md](../CONTRIBUTING.md). *New datasets and models are very welcome.*
