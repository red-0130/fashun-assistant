from __future__ import annotations

from typing import Any

from app.plugins.protocols import ConditionUISchema, SlotSchedulePolicy


class AvailabilityCondition:
    condition_id = "availability"
    priority = 10

    def ui_schema(self) -> ConditionUISchema:
        return ConditionUISchema(
            condition_id=self.condition_id,
            title="Availability",
            icon="shirt",
            json_schema={
                "type": "object",
                "properties": {
                    "only_clean": {
                        "type": "boolean",
                        "title": "Only clean / available items",
                        "default": True,
                    }
                },
            },
            default_value={"only_clean": True},
        )

    async def resolve_context(
        self, raw_params: dict[str, Any], user_context: dict[str, Any]
    ) -> dict[str, Any]:
        return {"only_clean": bool(raw_params.get("only_clean", True))}

    def adjust_slot_policy(
        self, resolved_ctx: dict[str, Any], policy: SlotSchedulePolicy
    ) -> SlotSchedulePolicy:
        return policy

    def allows_garment(
        self, garment: Any, resolved_ctx: dict[str, Any]
    ) -> tuple[bool, str | None]:
        if getattr(garment, "status", "active") != "active":
            return False, "garment_archived"
        if resolved_ctx.get("only_clean", True) and not getattr(
            garment, "is_available", True
        ):
            return False, "in_laundry"
        return True, None

    def scoring_directives(self, resolved_ctx: dict[str, Any]) -> dict[str, Any]:
        return {}
