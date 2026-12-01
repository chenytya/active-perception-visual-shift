"""Shared discrete camera action ordering for Phase 1."""

from enum import Enum


class Action(str, Enum):
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    TOP = "TOP"
    BACK = "BACK"
    CLOSER = "CLOSER"
    STOP = "STOP"


ACTIONS = tuple(Action)
ACTION_NAMES = tuple(action.value for action in ACTIONS)
