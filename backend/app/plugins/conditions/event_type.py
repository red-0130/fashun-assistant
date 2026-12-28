from __future__ import annotations

from typing import Any

from app.plugins.protocols import ConditionUISchema, SlotSchedulePolicy
from app.vision.fashion_clip import encode_text_context

_EVENT_SPECS: dict[str, dict[str, Any]] = {
    "casual": {
        "min_f": 1,
        "max_f": 3,
        "target_f": 2.0,
        "max_spread": 2.0,
        "deny": frozenset({"cocktail_formal_dress", "necktie"}),
        "prompt": "everyday casual street outfit",
    },
    "work_office": {
        "min_f": 3,
        "max_f": 5,
        "target_f": 3.5,
        "max_spread": 1.5,
        "deny": frozenset(
            {
                "sweatpants",
                "shorts",
                "sandals",
                "tank_top",
                "hoodie",
                "athletic_runners",
                "romper",
                "cap",
                "visor",
                "mini_skirt",
            }
        ),
        "prompt": "professional work office business attire",
    },
    "smart_casual": {
        "min_f": 2,
        "max_f": 4,
        "target_f": 3.0,
        "max_spread": 1.5,
        "deny": frozenset(
            {"sweatpants", "tank_top", "athletic_runners", "sandals", "shorts", "visor"}
        ),
        "prompt": "polished smart casual outfit",
    },
    "formal": {
        "min_f": 4,
        "max_f": 5,
        "target_f": 4.5,
        "max_spread": 1.0,
        "deny": frozenset(
            {
                "sweatpants",
                "shorts",
                "sandals",
                "tank_top",
                "hoodie",
                "sweatshirt",
                "t_shirt",
                "jeans",
                "cargo_pants",
                "athletic_runners",
                "low_top_sneakers",
                "cap",
                "visor",
                "bucket_hat",
                "backpack",
                "romper",
            }
        ),
        "prompt": "formal black tie evening attire",
    },
    "date_night": {
        "min_f": 3,
        "max_f": 5,
        "target_f": 3.5,
        "max_spread": 1.5,
        "deny": frozenset({"sweatpants", "athletic_runners", "visor", "backpack"}),
        "prompt": "stylish date night dinner outfit",
    },
    "athletic_outdoors": {
        "min_f": 1,
        "max_f": 2,
        "target_f": 1.5,
        "max_spread": 1.5,
        "deny": frozenset(
            {
                "blazer",
                "dress_shirt",
                "tailored_trousers",
                "oxford_derby",
                "heels",
                "cocktail_formal_dress",
                "necktie",
                "loafers",
            }
        ),
        "prompt": "athletic outdoor activewear outfit",
    },
    "lounge": {
        "min_f": 1,
        "max_f": 2,
        "target_f": 1.0,
        "max_spread": 1.5,
        "deny": frozenset(
            {
                "blazer",
                "dress_shirt",
                "tailored_trousers",
                "oxford_derby",
                "heels",
                "cocktail_formal_dress",
                "necktie",
            }
        ),
        "prompt": "relaxed comfortable home loungewear",
    },
}

_TOLERANT_SLOTS = frozenset({"outerwear", "accessory"})


class EventTypeCondition:
    condition_id = "event_type"
    priority = 30

    def __init__(self, models_dir: str = "./data/models", vision_backend: str = "auto") -> None:
        self.models_dir = models_dir
        self.vision_backend = vision_backend

    def ui_schema(self) -> ConditionUISchema:
        return ConditionUISchema(
            condition_id=self.condition_id,
            title="Event",
            icon="calendar",
            json_schema={
                "type": "object",
                "properties": {
                    "event": {
                        "type": "string",
                        "enum": list(_EVENT_SPECS.keys()),
                        "default": "casual",
                    }
                },
            },
            default_value={"event": "casual"},
        )

    async def resolve_context(
        self, raw_params: dict[str, Any], user_context: dict[str, Any]
    ) -> dict[str, Any]:
        event = str(raw_params.get("event", "casual"))
        if event not in _EVENT_SPECS:
            event = "casual"
        return {"event": event}

    def adjust_slot_policy(
        self, resolved_ctx: dict[str, Any], policy: SlotSchedulePolicy
    ) -> SlotSchedulePolicy:
        return policy

    def allows_garment(
        self, garment: Any, resolved_ctx: dict[str, Any]
    ) -> tuple[bool, str | None]:
        event = str(resolved_ctx.get("event", "casual"))
        spec = _EVENT_SPECS.get(event, _EVENT_SPECS["casual"])
        category = str(getattr(garment, "category", ""))
        if category in spec["deny"]:
            return False, f"category_denied_for_{event}"

        slot = str(getattr(garment, "slot", ""))
        tol = 1 if slot in _TOLERANT_SLOTS else 0
        formality = int(getattr(garment, "formality", 3))
        if formality < spec["min_f"] - tol or formality > spec["max_f"] + tol:
            return False, f"formality_out_of_range_for_{event}"
        return True, None

    def scoring_directives(self, resolved_ctx: dict[str, Any]) -> dict[str, Any]:
        event = str(resolved_ctx.get("event", "casual"))
        spec = _EVENT_SPECS.get(event, _EVENT_SPECS["casual"])
        return {
            "event": event,
            "target_formality": float(spec["target_f"]),
            "max_formality_spread": float(spec["max_spread"]),
            "context_clip_vector": encode_text_context(
                spec["prompt"],
                models_dir=self.models_dir,
                vision_backend=self.vision_backend,
            ),
        }
