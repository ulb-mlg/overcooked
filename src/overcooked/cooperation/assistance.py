from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class CounterHandover:
    """A different chef picks up the item that the helper put on a counter."""

    timestamp: Literal["drop", "pickup"] = "drop"

    def __post_init__(self):
        if self.timestamp not in ("drop", "pickup"):
            raise ValueError("choose drop or pickup")


@dataclass(frozen=True)
class ConstructiveInterdependence(CounterHandover):
    """Count only handovers on a delivered item's path. Exclude returns to an earlier holder."""
