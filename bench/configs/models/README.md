# Benchmark modelleri / Benchmark models

Benchmark'a model eklemek için bu klasöre **tek bir YAML dosyası** ekle, kod yazmana gerek yok.
*To add a model to the benchmark, add **one YAML file** here. No code needed.*

```yaml
name: my-model                    # zorunlu: kısa ad (harf, rakam, . _ -) / required short name
model_id: org/model-name          # zorunlu: Hugging Face id ya da yerel yol / required HF id or path
query_prefix: "query: "           # isteğe bağlı; yazılmazsa bilinen aileler için otomatik
document_prefix: "passage: "      # optional; auto-detected for known families (E5, BGE, Nomic)
batch_size: 32                    # isteğe bağlı / optional
model_kwargs: {device: cpu}       # isteğe bağlı / optional (SentenceTransformer arguments)
license: MIT                      # modelin lisansı (zorunlu tut) / the model's license
params_millions: 118              # parametre sayısı (milyon) / parameter count (millions)
notes: Kısa not / short note
```

Sonra / Then:

```bash
turkrag-bench run --models my-model     # yalnızca yeni modelin hücrelerini çalıştırır / runs only its cells
git add bench/configs/models/my-model.yaml bench/results/ bench/LEADERBOARD.md
```

Kurallar / Rules: model herkese açık ve lisansı açık kaynak ya da araştırmaya izin veren bir lisans
olmalı; sonuç dosyalarını (`bench/results/*.json`) PR'a ekle.
*The model must be public with a permissive or research-friendly license; include the result files
in your PR.*

**Güvenlik / Security:** `model_kwargs` içinde `trust_remote_code: true` olan kartlar varsayılan olarak reddedilir, çünkü bu ayar modelin deposundaki kodu sizin makinenizde çalıştırır. Modeli inceledikten sonra `TURKRAG_ALLOW_REMOTE_CODE=1` ile izin verin. *Cards with `trust_remote_code: true` are refused by default because it runs the model repository's code on your machine; review the model, then set `TURKRAG_ALLOW_REMOTE_CODE=1`.*
