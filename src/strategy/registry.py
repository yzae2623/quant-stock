"""策略注册表。"""

from __future__ import annotations

from src.strategy.base import StrategyEntry

__all__ = [
    "register_strategy",
    "get_strategy",
    "get_strategy_registry",
    "list_strategy_names",
]

_REGISTRY: dict[str, StrategyEntry] = {}


def register_strategy(entry: StrategyEntry) -> StrategyEntry:
    _REGISTRY[entry.name] = entry
    return entry


def get_strategy(name: str) -> StrategyEntry:
    if name not in _REGISTRY:
        raise KeyError(f"未注册的策略: {name}，已注册: {list(_REGISTRY.keys())}")
    return _REGISTRY[name]


def get_strategy_registry() -> dict[str, StrategyEntry]:
    return dict(_REGISTRY)


def list_strategy_names() -> list[str]:
    return list(_REGISTRY.keys())
