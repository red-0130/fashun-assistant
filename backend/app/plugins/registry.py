from __future__ import annotations

from typing import TYPE_CHECKING

from app.plugins.protocols import (
    ConditionPlugin,
    ConditionUISchema,
    FeatureModule,
    ScoringRulePlugin,
)

if TYPE_CHECKING:
    from app.config import Settings


class PluginRegistry:
    def __init__(self) -> None:
        self._conditions: dict[str, ConditionPlugin] = {}
        self._scoring_rules: dict[str, ScoringRulePlugin] = {}
        self._feature_modules: dict[str, FeatureModule] = {}

    def register_condition(self, plugin: ConditionPlugin) -> None:
        if plugin.condition_id in self._conditions:
            raise ValueError(f"Duplicate condition plugin id: {plugin.condition_id!r}")
        self._conditions[plugin.condition_id] = plugin

    def register_scoring_rule(self, rule: ScoringRulePlugin) -> None:
        if rule.rule_id in self._scoring_rules:
            raise ValueError(f"Duplicate scoring rule id: {rule.rule_id!r}")
        self._scoring_rules[rule.rule_id] = rule

    def register_feature_module(self, module: FeatureModule) -> None:
        if module.module_id in self._feature_modules:
            raise ValueError(f"Duplicate feature module id: {module.module_id!r}")
        self._feature_modules[module.module_id] = module

    @property
    def conditions(self) -> list[ConditionPlugin]:
        return sorted(
            self._conditions.values(), key=lambda p: (p.priority, p.condition_id)
        )

    @property
    def scoring_rules(self) -> list[ScoringRulePlugin]:
        return list(self._scoring_rules.values())

    @property
    def feature_modules(self) -> list[FeatureModule]:
        return list(self._feature_modules.values())

    def get_condition(self, condition_id: str) -> ConditionPlugin | None:
        return self._conditions.get(condition_id)

    def get_scoring_rule(self, rule_id: str) -> ScoringRulePlugin | None:
        return self._scoring_rules.get(rule_id)

    def condition_schemas(self) -> list[ConditionUISchema]:
        return [plugin.ui_schema() for plugin in self.conditions]


def build_default_registry(settings: Settings) -> PluginRegistry:
    from app.plugins.conditions.availability import AvailabilityCondition
    from app.plugins.conditions.color_harmony import ColorHarmonyCondition
    from app.plugins.conditions.event_type import EventTypeCondition
    from app.plugins.conditions.mood import MoodCondition
    from app.plugins.conditions.weather import WeatherCondition
    from app.plugins.scoring.color_rule import ColorHarmonyRule
    from app.plugins.scoring.formality_rule import FormalityRule
    from app.plugins.scoring.thermal_rule import ThermalFitRule
    from app.plugins.scoring.vibe_rule import VibeAffinityRule

    registry = PluginRegistry()
    registry.register_condition(AvailabilityCondition())
    registry.register_condition(
        WeatherCondition(
            open_meteo_url=settings.open_meteo_url,
            timeout_sec=settings.open_meteo_timeout_sec,
        )
    )
    registry.register_condition(
        EventTypeCondition(
            models_dir=settings.models_dir,
            vision_backend=settings.vision_backend,
        )
    )
    registry.register_condition(
        MoodCondition(
            models_dir=settings.models_dir,
            vision_backend=settings.vision_backend,
        )
    )
    registry.register_condition(ColorHarmonyCondition())

    registry.register_scoring_rule(ColorHarmonyRule())
    registry.register_scoring_rule(ThermalFitRule())
    registry.register_scoring_rule(FormalityRule())
    registry.register_scoring_rule(VibeAffinityRule())
    return registry
