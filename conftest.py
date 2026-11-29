"""Root pytest configuration.

Skips doctest collection of modules whose optional dependencies are missing, so
``pytest --doctest-modules src tests`` works with a core-only install.
"""

import importlib.util

OPTIONAL_MODULES = {
    "src/turkrag/integrations/langchain.py": ("langchain_core", "langchain_text_splitters"),
    "src/turkrag/integrations/llamaindex.py": ("llama_index.core",),
    "src/turkrag/stem/zemberek.py": ("zemberek",),
}


def _missing(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is None
    except ModuleNotFoundError:
        return True


collect_ignore = [
    path for path, deps in OPTIONAL_MODULES.items() if any(_missing(dep) for dep in deps)
]
