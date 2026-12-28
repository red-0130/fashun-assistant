"""Pluggable deterministic scoring rules for outfit evaluation."""

from app.plugins.scoring.color_rule import ColorHarmonyRule
from app.plugins.scoring.formality_rule import FormalityRule
from app.plugins.scoring.thermal_rule import ThermalFitRule
from app.plugins.scoring.vibe_rule import VibeAffinityRule

__all__ = [
    "ColorHarmonyRule",
    "FormalityRule",
    "ThermalFitRule",
    "VibeAffinityRule",
]
