from __future__ import annotations

import inspect
from collections import defaultdict
from collections.abc import Callable
from typing import Any

EventHandler = Callable[..., Any]


class DomainEventBus:
    def __init__(self) -> None:
        self._handlers: dict[str, list[EventHandler]] = defaultdict(list)

    def subscribe(self, event_name: str, handler: EventHandler) -> None:
        self._handlers[event_name].append(handler)

    async def emit(self, event_name: str, **payload: Any) -> None:
        for handler in list(self._handlers.get(event_name, ())):
            result = handler(**payload)
            if inspect.isawaitable(result):
                await result
