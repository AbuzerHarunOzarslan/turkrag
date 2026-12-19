# Veri kartı / Data card: `scidocs-tr`

| | |
|---|---|
| **Kaynak / Source** | [trmteb/scidocs-tr](https://huggingface.co/datasets/trmteb/scidocs-tr/tree/b78658b59f113f65963e070d3f05303bc4faa518) · TR-MTEB v1.1, `TRSCIDOCS` |
| **Sürüm / Revision** | `b78658b59f113f65963e070d3f05303bc4faa518` |
| **Lisans / License** | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Veri kartı / Dataset card](https://huggingface.co/datasets/trmteb/scidocs-tr/blob/b78658b59f113f65963e070d3f05303bc4faa518/README.md) · [SCIDOCS lisansı / Upstream license](https://github.com/allenai/scidocs/blob/master/LICENSE) |
| **Bölüm / Split** | `corpus/corpus-*`, `queries/queries-*`, `data/test-*` (Parquet) |
| **Boyut / Size** | 25,657 belge / documents · 1,000 sorgu / queries · 29,928 qrels (4,928 pozitif / positive) |
| **Yükleyici / Loader** | `turkrag.bench.datasets.load_dataset("scidocs-tr")` |

## İçerik / Contents

Türkçeye çevrilmiş bir makale başlığıyla, o makalenin atıf yaptığı yayınlar aranır.
Özetler makine çevirisidir. Derlemdeki İngilizce başlıklar korunur ve özetin önüne eklenir.
Tüm derlem kullanılır. Yükleyici yalnızca pozitif ilgililik etiketlerini tutar.

*Given a Turkish paper title, retrieve the papers it cites. The abstracts are machine
translated. Each document retains its original English title followed by the Turkish
abstract. Evaluation uses the full corpus and all positive test judgements, excluding
zero scores. The earlier TR-MTEB v1 subset is not directly comparable.*

## Hızlı deneme / Smoke test

Depo kökünde / From the repository root:

```bash
uv run --extra bench turkrag-bench run --datasets scidocs-tr --limit-queries 3 \
  --retrievers bm25 --stemmers snowball --chunkers none --no-leaderboard --output /tmp/scidocs-tr
```

## Atıf / Attribution

- [Cohan et al., SPECTER (ACL 2020)](https://aclanthology.org/2020.acl-main.207/) · [SCIDOCS](https://github.com/allenai/scidocs)
- [Baysan & Gungor, TR-MTEB (Findings of EMNLP 2025), Table 8](https://aclanthology.org/2025.findings-emnlp.471/) · Türkçe çeviri / Turkish translation

Veri depoya dahil değildir. Yeniden dağıtırken kaynakları belirtin, lisans bağlantısını
verin ve değişiklikleri açıklayın.
*Data is downloaded on demand. When redistributing, credit the sources, link the license
and indicate changes.*
