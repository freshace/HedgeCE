"""AdaCE-v9 — endogenous-anchor cardinality layer with schema-RAG memory.

The heavy classes are exposed lazily so that importing a submodule (e.g. the
catalog builder) does not drag torch into the process.
"""

from .config import AnchorConfig, CatalogConfig, GateConfig, MemoryConfig, SchedulerConfig, V9Config

_LAZY = {
    "EndogenousAnchor": (".anchor.endogenous", "EndogenousAnchor"),
    "SchemaRAG": (".memory.schema_rag", "SchemaRAG"),
    "AdaCEv9": (".model.system", "AdaCEv9"),
}

__all__ = ["V9Config", "CatalogConfig", "AnchorConfig", "MemoryConfig", "GateConfig",
           "SchedulerConfig", "EndogenousAnchor", "SchemaRAG", "AdaCEv9"]

__version__ = "9.0.0"


def __getattr__(name: str):
    if name in _LAZY:
        import importlib

        mod_name, attr = _LAZY[name]
        mod = importlib.import_module(mod_name, __name__)
        return getattr(mod, attr)
    raise AttributeError(name)
