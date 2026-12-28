from __future__ import annotations

from typing import Any

from app.plugins.protocols import ConditionUISchema, SlotSchedulePolicy

_MODES = (
    "auto",
    "neutral_anchor",
    "monochrome",
    "analogous",
    "complementary",
    "high_contrast",
)


class ColorHarmonyCondition:
    condition_id = "color_harmony"
    priority = 50

    def ui_schema(self) -> ConditionUISchema:
        return ConditionUISchema(
            condition_id=self.condition_id,
            title="Color Harmony",
            icon="palette",
            json_schema={
                "type": "object",
                "properties": {
                    "mode": {
                        "type": "string",
                        "enum": list(_MODES),
                        "default": "auto",
                    }
                },
            },
            default_value={"mode": "auto"},
        )

    async def resolve_context(
        self, raw_params: dict[str, Any], user_context: dict[str, Any]
    ) -> dict[str, Any]:
        mode = str(raw_params.get("mode", "auto"))
        if mode not in _MODES:
            mode = "auto"
        return {"mode": mode}

    def adjust_slot_policy(
        self, resolved_ctx: dict[str, Any], policy: SlotSchedulePolicy
    ) -> SlotSchedulePolicy:
        return policy

    def allows_garment(
        self, garment: Any, resolved_ctx: dict[str, Any]
    ) -> tuple[bool, str | None]:
        return True, None

    def scoring_directives(self, resolved_ctx: dict[str, Any]) -> dict[str, Any]:
        return {"harmony_mode": str(resolved_ctx.get("mode", "auto"))}
