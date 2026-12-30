"""Fail-closed checks on integer amounts in a consistent unit per policy."""
from .guard import Decision, Policy, check, execute

__all__ = ["Decision", "Policy", "check", "execute"]
