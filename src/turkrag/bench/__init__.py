"""End-to-end Turkish retrieval benchmark (``turkrag-bench``).

Requires ``pip install "turkrag[bench]"``. See ``bench/README.md`` in the
repository for the workflow; the building blocks are importable:

* :mod:`turkrag.bench.datasets`: dataset container and loaders.
* :mod:`turkrag.bench.metrics`: Recall@k, MRR@k, nDCG@k.
* :mod:`turkrag.bench.config`: grid and model-card YAML loading.
* :mod:`turkrag.bench.runner`: grid execution and result files.
* :mod:`turkrag.bench.leaderboard`: ``LEADERBOARD.md`` rendering.
"""
