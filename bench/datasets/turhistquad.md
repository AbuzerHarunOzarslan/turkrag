# Veri kartı / Data card: `turhistquad`

| | |
|---|---|
| **Kaynak / Source** | [`mteb/TurHistQuadRetrieval`](https://huggingface.co/datasets/mteb/TurHistQuadRetrieval) (MTEB / TR-MTEB retrieval task) |
| **Asıl veri / Upstream** | [`asparius/TurHistQuAD`](https://huggingface.co/datasets/asparius/TurHistQuAD) ← [okanvk/Turkish-Reading-Comprehension-Question-Answering-Dataset](https://github.com/okanvk/Turkish-Reading-Comprehension-Question-Answering-Dataset) |
| **Lisans / License** | **MIT**. Hugging Face'teki MTEB kartı da (`license: mit`), asıl GitHub reposu da MIT. *Both the MTEB card and the upstream GitHub repository are MIT-licensed* (kontrol tarihi / checked 2026-11-30). |
| **Dil / Language** | Türkçe / Turkish |
| **Bölüm / Split** | `test` |
| **Boyut / Size** | 1,213 belge / documents · 1,024 sorgu / queries · 2,048 qrels |
| **Ortalama belge / Avg. document** | 172 karakter; medyan 22, en uzun 10,521 / 172 chars (median 22, max 10,521) |
| **turkrag yükleyicisi / loader** | `turkrag.bench.datasets.load_dataset("turhistquad")` |

## İçerik / Contents

Türkçe okuduğunu anlama soru-cevap verisi (THQuAD), MTEB tarafından retrieval görevine
dönüştürülmüş. Metinlerin çoğu Osmanlı tarihi ansiklopedi metinleri, bir kısmı teknoloji
yarışması raporları (ör. İHA, güneş arabası).

*Turkish reading-comprehension QA (THQuAD) converted to retrieval by MTEB. Most passages are
encyclopaedic Ottoman-history texts; some are technical competition reports.*

**Önemli / Important:** Her sorunun **iki** ilgili belgesi var:

1. sorunun bağlam pasajı, ve
2. **kısa cevap metni** ayrı bir belge olarak (ör. `"72"`, `"Osmanlılar"`).

Bu yüzden belgelerin çoğu çok kısa (medyan 22 karakter) ve Recall@5 için tavan 1.0 olsa da kısa
cevap belgelerini bulmak zordur. Sonuçları MTEB ile karşılaştırılabilir tutmak için bu kurgu
değiştirilmeden kullanılmıştır.

*Every question has **two** relevant documents: its context passage and the **short answer
string** stored as a separate document. This is MTEB's construction and is kept unchanged so that
numbers stay comparable with MTEB.*

## Değerlendirme / Evaluation

- Belgeler `title + " " + text` olarak indekslenir (MTEB ile aynı).
  *Documents are indexed as `title + " " + text`, as in MTEB.*
- Chunker'lar her belgeyi parçalara böler; bir belgenin sırası en iyi parçasının sırasıdır
  (max-pooling). `none` chunker'ı belgeyi olduğu gibi indeksler.
  *Chunkers split each document; a document's rank is the rank of its best chunk (max-pooling).
  The `none` chunker indexes documents as-is.*
- Metrikler `trec_eval`/MTEB kurallarıyla hesaplanır (doğrusal kazançlı nDCG).
  *Metrics follow `trec_eval`/MTEB conventions (linear-gain nDCG).*

## Atıf / Citation

```bibtex
@inproceedings{soygazi2021thquad,
  author    = {Soygazi, Fatih and Çiftçi, Okan and Kök, Uğurcan and Cengiz, Soner},
  title     = {THQuAD: Turkish Historic Question Answering Dataset for Reading Comprehension},
  booktitle = {2021 6th International Conference on Computer Science and Engineering (UBMK)},
  pages     = {215--220},
  year      = {2021},
  doi       = {10.1109/UBMK52708.2021.9559013}
}
```

MTEB'e de atıf yapın / Please also cite MTEB (Muennighoff et al., 2022; Enevoldsen et al., 2025).
