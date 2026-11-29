"""A tiny name -> class registry shared by chunkers, stemmers and retrievers.

Registries let users select components by string (``stemmer="snowball"``) and let
contributors add a component by writing one decorated class.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Generic, TypeVar

__all__ = ["Registry"]

T = TypeVar("T")


class Registry(Generic[T]):
    """Map short names to component classes.

    Args:
        kind: Human-readable component kind used in error messages
            (e.g. ``"stemmer"``).
    """

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._classes: dict[str, type[T]] = {}

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        """Return a class decorator that registers the class under ``name``.

        Args:
            name: Lowercase identifier, e.g. ``"snowball"``.

        Returns:
            A decorator that returns the class unchanged.

        Raises:
            ValueError: If ``name`` is already registered to another class.
        """
        key = name.lower()

        def decorator(cls: type[T]) -> type[T]:
            existing = self._classes.get(key)
            if existing is not None and existing is not cls:
                raise ValueError(f"{self.kind} {key!r} is already registered to {existing!r}")
            self._classes[key] = cls
            return cls

        return decorator

    def get(self, name: str) -> type[T]:
        """Return the class registered under ``name``.

        Args:
            name: Registered name (case-insensitive).

        Returns:
            The registered class.

        Raises:
            KeyError: If no class is registered under ``name``.
        """
        try:
            return self._classes[name.lower()]
        except KeyError:
            available = ", ".join(sorted(self._classes)) or "none"
            raise KeyError(f"Unknown {self.kind} {name!r}. Available: {available}") from None

    def create(self, name: str, **kwargs: Any) -> T:
        """Instantiate the class registered under ``name``.

        Args:
            name: Registered name (case-insensitive).
            **kwargs: Constructor arguments.

        Returns:
            A new instance.
        """
        return self.get(name)(**kwargs)

    def names(self) -> list[str]:
        """Return all registered names, sorted."""
        return sorted(self._classes)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name.lower() in self._classes
