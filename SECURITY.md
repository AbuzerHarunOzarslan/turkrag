# Güvenlik / Security

## Desteklenen sürümler / Supported versions

Güvenlik düzeltmeleri en son sürüme yapılır. *Security fixes go into the latest release.*

| Sürüm / Version | Destek / Supported |
|---|---|
| 0.1.x | ✅ |

## Açık bildirme / Reporting a vulnerability

Lütfen güvenlik açıklarını **herkese açık issue olarak bildirmeyin.** Bunun yerine GitHub'ın özel bildirim formunu kullanın:
[Report a vulnerability](https://github.com/AbuzerHarunOzarslan/turkrag/security/advisories/new)

*Please do **not** open a public issue. Use GitHub's private reporting form instead (link above).*

Bildirimde şunlar olsun: etkilenen sürüm, açığı yeniden üretme adımları ve olası etkisi. *Include the affected version, steps to reproduce and the possible impact.*

Bu proje gönüllü olarak, tek kişi tarafından sürdürülüyor. Bildirimi birkaç gün içinde yanıtlamaya, doğrulanan açıkları düzeltip bir güvenlik duyurusu (GitHub Security Advisory) yayımlamaya çalışırım. Düzeltme yayımlanana kadar ayrıntıları gizli tutmanızı rica ederim.

*This is a volunteer, single-maintainer project. I aim to reply within a few days, fix confirmed issues and publish a GitHub Security Advisory. Please keep details private until a fix is released.*

## Kapsam notları / Scope notes

- `VectorRetriever` / `SentenceTransformerEmbedder` modelleri Hugging Face'ten indirir. `trust_remote_code` varsayılan olarak kapalıdır; yalnızca güvendiğiniz modeller için açın. *Models are downloaded from Hugging Face; `trust_remote_code` is off by default; enable it only for models you trust.*
- `turkrag-bench`, YAML yapılandırmalarını `yaml.safe_load` ile okur. *The benchmark reads YAML with `safe_load`.*
- Benchmark model kartları (`bench/configs/models/*.yaml`) `trust_remote_code` içeriyorsa `turkrag-bench` çalışmayı reddeder; modeli inceledikten sonra `TURKRAG_ALLOW_REMOTE_CODE=1` ile izin verilir. Model kartı ekleyen PR'larda bu alana özellikle dikkat edin. *Model cards with `trust_remote_code` are refused unless `TURKRAG_ALLOW_REMOTE_CODE=1` is set; review model-card PRs for it.*
