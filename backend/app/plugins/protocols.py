from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, Field


class ConditionUISchema(BaseModel):
    condition_id: str
    title: str
    icon: str
    json_schema: dict[str, Any]
    default_value: dict[str, Any]


class SlotSchedulePolicy(BaseModel):
    required_slots: set[str] = Field(default_factory=set)
    optional_slots: set[str] = Field(default_factory=set)
    forbidden_slots: set[str] = Field(default_factory=set)
    target_torso_warmth: float | None = None
    warmth_tolerance: float = 1.5


class RuleScore(BaseModel):
    rule_id: str
    score: float
    weight: float
    reasons: list[str] = Field(default_factory=list)


class ConditionPlugin(Protocol):
    condition_id: str
    priority: int

    def ui_schema(self) -> ConditionUISchema: ...

    async def resolve_context(
        self, raw_params: dict[str, Any], user_context: dict[str, Any]
    ) -> dict[str, Any]: ...

    def adjust_slot_policy(
        self, resolved_ctx: dict[str, Any], policy: SlotSchedulePolicy
    ) -> SlotSchedulePolicy: ...

    def allows_garment(
        self, garment: Any, resolved_ctx: dict[str, Any]
    ) -> tuple[bool, str | None]: ...

    def scoring_directives(self, resolved_ctx: dict[str, Any]) -> dict[str, Any]: ...


class ScoringRulePlugin(Protocol):
    rule_id: str
    default_weight: float

    def evaluate(
        self, items_by_slot: dict[str, Any], directives: dict[str, Any]
    ) -> RuleScore: ...


class VisionProvider(Protocol):
    provider_id: str

    async def extract(self, image_bytes: bytes, **kwargs: Any) -> dict[str, Any]: ...


class FeatureModule(Protocol):
    module_id: str

    def register_routes(self, api_router: Any) -> None: ...

    def subscribe_events(self, event_bus: Any) -> None: ...
