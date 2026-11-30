"""Reproduce the significance table in bench/FINDINGS.md.

Run from the repository root:  python bench/findings.py [out.json]
Paired bootstrap (10,000 resamples, fixed seed) on per-query nDCG@10, Holm-corrected.
"""

import json
import pathlib
import sys

from turkrag.bench.stats import bootstrap_ci, holm, paired_bootstrap

sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

RES = pathlib.Path("bench/results")
rows = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in RES.glob("*.json")}


def key(chunker, retriever, stemmer, model):
    return f"turhistquad__{chunker}__{retriever}__{stemmer}__{model}"


def best(retriever):
    cands = [r for r in rows.values() if r["retriever"] == retriever]
    r = max(cands, key=lambda r: r["metrics"]["ndcg@10"])
    return key(r["chunker"], r["retriever"], r["stemmer"], r["model"])


best_vector = best("vector")
best_vec_model = rows[best_vector]["model"]
best_hybrid = best("hybrid")

comparisons = []  # (group, label, A, B)
for ch in ["none", "sentence-300-0", "sentence-300-1", "window-2-1"]:
    for st in ["snowball", "zemberek", "prefix"]:
        comparisons.append(
            (
                "stem",
                f"BM25 {st} vs none — {ch}",
                key(ch, "bm25", st, "-"),
                key(ch, "bm25", "none", "-"),
            )
        )
for st in ["none", "snowball"]:
    comparisons.append(
        (
            "chunk",
            f"BM25 ({st}) sentence-300-0 vs none",
            key("sentence-300-0", "bm25", st, "-"),
            key("none", "bm25", st, "-"),
        )
    )
comparisons.append(
    (
        "chunk",
        f"vector ({best_vec_model}) sentence-300-0 vs none",
        key("sentence-300-0", "vector", "-", best_vec_model),
        key("none", "vector", "-", best_vec_model),
    )
)
comparisons.append(("method", "best hybrid vs best vector", best_hybrid, best_vector))
comparisons.append(
    (
        "model",
        "vector e5-base vs bert-base-turkish-nli-stsb (sentence-300-0)",
        key("sentence-300-0", "vector", "-", "multilingual-e5-base"),
        key("sentence-300-0", "vector", "-", "bert-base-turkish-nli-stsb"),
    )
)
# extra context: does the small model lose to the base model inside hybrid?
comparisons.append(
    (
        "model",
        "best hybrid vs same config with e5-small",
        best_hybrid,
        best_hybrid.replace("multilingual-e5-base", "multilingual-e5-small"),
    )
)

# close neighbours: where we expect little or no difference
S0 = "sentence-300-0"
comparisons.append(
    (
        "stem",
        "BM25 zemberek vs snowball — sentence-300-0",
        key(S0, "bm25", "zemberek", "-"),
        key(S0, "bm25", "snowball", "-"),
    )
)
comparisons.append(
    (
        "stem",
        "BM25 prefix vs snowball — sentence-300-0",
        key(S0, "bm25", "prefix", "-"),
        key(S0, "bm25", "snowball", "-"),
    )
)
comparisons.append(
    (
        "chunk",
        "BM25 (zemberek) sentence-300-1 vs sentence-300-0",
        key("sentence-300-1", "bm25", "zemberek", "-"),
        key(S0, "bm25", "zemberek", "-"),
    )
)
comparisons.append(
    (
        "chunk",
        f"vector ({best_vec_model}) window-2-1 vs sentence-300-0",
        key("window-2-1", "vector", "-", best_vec_model),
        key(S0, "vector", "-", best_vec_model),
    )
)
comparisons.append(
    (
        "model",
        "vector e5-base vs e5-small (sentence-300-0)",
        key(S0, "vector", "-", "multilingual-e5-base"),
        key(S0, "vector", "-", "multilingual-e5-small"),
    )
)
best_bm25 = best("bm25")
comparisons.append(("method", "best vector vs best BM25", best_vector, best_bm25))

out = []
for group, label, a, b in comparisons:
    if a == b or a not in rows or b not in rows:
        print("skip", label, a, b, file=sys.stderr)
        continue
    res = paired_bootstrap(rows[a]["per_query"]["ndcg@10"], rows[b]["per_query"]["ndcg@10"])
    out.append({"group": group, "label": label, "a": a, "b": b, **res.__dict__})
adj = holm([o["p_value"] for o in out])
for o, p in zip(out, adj, strict=True):
    o["p_holm"] = p
    o["sig_holm"] = p < 0.05

print("| Karşılaştırma / Comparison | A | B | A − B | %95 GA / 95% CI | p | p (Holm) | Sonuç |")
print("|---|---:|---:|---:|---|---:|---:|---|")
for o in out:
    verdict = "**anlamlı / significant**" if o["sig_holm"] else "fark yok / no difference"
    print(
        f"| {o['label']} | {o['mean_a']:.4f} | {o['mean_b']:.4f} | {o['diff']:+.4f} | "
        f"[{o['ci_low']:+.4f}, {o['ci_high']:+.4f}] | "
        f"{o['p_value']:.4f} | {o['p_holm']:.4f} | {verdict} |"
    )

print("\nbest_vector", best_vector, "best_hybrid", best_hybrid)
for k in [best_hybrid, best_vector]:
    print(k, rows[k]["metrics"]["ndcg@10"], bootstrap_ci(rows[k]["per_query"]["ndcg@10"]))
if len(sys.argv) > 1:
    pathlib.Path(sys.argv[1]).write_text(json.dumps(out, indent=1), encoding="utf-8")
