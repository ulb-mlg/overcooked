from os import environ

environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

from . import env
from .env import Overcooked
from .mdp import Action, OvercookedEnv, OvercookedGridworld, OvercookedState, Recipe


__version__ = "0.1.0"

__all__ = [
    "Overcooked",
    "env",
    "Action",
    "OvercookedEnv",
    "OvercookedGridworld",
    "OvercookedState",
    "Recipe",
    "__version__",
]
