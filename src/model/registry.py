"""模型注册表。"""

from __future__ import annotations

from src.model.base import ModelEntry

__all__ = [
    "register_model",
    "get_model",
    "get_model_registry",
    "list_model_names",
]

_REGISTRY: dict[str, ModelEntry] = {}


def register_model(entry: ModelEntry) -> ModelEntry:
    _REGISTRY[entry.name] = entry
    return entry


def get_model(name: str) -> ModelEntry:
    if name not in _REGISTRY:
        raise KeyError(f"未注册的模型: {name}，已注册: {list(_REGISTRY.keys())}")
    return _REGISTRY[name]


def get_model_registry() -> dict[str, ModelEntry]:
    return dict(_REGISTRY)


def list_model_names() -> list[str]:
    return list(_REGISTRY.keys())
