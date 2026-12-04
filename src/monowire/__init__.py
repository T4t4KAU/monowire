"""MiniMax H3 inference and CPU-only graph planning."""

from importlib import import_module

# Graph planning only needs Python's standard library. Import runtime components
# on first access so inspection tools also work on a CPU-only submission host.
_EXPORTS = {
    "CacheConfig": ".cache",
    "ContinuousConfig": ".continuous",
    "ContinuousEngine": ".continuous_engine",
    "MemoryLimits": ".memory",
    "DeviceMemoryLimits": ".device_memory",
    "PipelineTopology": ".topology",
    "create_continuous_engine": ".models.h3.runtime",
    "create_phased_engine": ".models.h3.phased",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
