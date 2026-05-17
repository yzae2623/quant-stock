"""因子注册表。"""

from __future__ import annotations

from src.factor.base import FactorEntry

__all__ = [
    "register_factor",
    "get_factor",
    "get_factor_registry",
    "list_factor_names",
]

_REGISTRY: dict[str, FactorEntry] = {}


def register_factor(entry: FactorEntry) -> FactorEntry:
    _REGISTRY[entry.name] = entry
    return entry


def get_factor(name: str) -> FactorEntry:
    if name not in _REGISTRY:
        raise KeyError(f"未注册的因子: {name}，已注册: {list(_REGISTRY.keys())}")
    return _REGISTRY[name]


def get_factor_registry() -> dict[str, FactorEntry]:
    return dict(_REGISTRY)


def list_factor_names() -> list[str]:
    return list(_REGISTRY.keys())
