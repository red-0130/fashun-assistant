from __future__ import annotations

from typing import Any

from app.plugins.protocols import ConditionUISchema, SlotSchedulePolicy
from app.vision.fashion_clip import encode_text_context

_MOOD_SPECS: dict[str, dict[str, Any]] = {
    "minimalist": {
        "target_chroma_range": [0.0, 0.06],
        "target_lightness_contrast": 0.35,
        "preferred_harmony": "neutral_anchor",
        "prompt": "minimalist clean monochrome tailored wardrobe",
    },
    "bold": {
        "target_chroma_range": [0.10, 0.28],
        "target_lightness_contrast": 0.45,
        "preferred_harmony": "complementary",
        "prompt": "bold vibrant statement fashion outfit",
    },
    "cozy": {
        "target_chroma_range": [0.02, 0.12],
        "target_lightness_contrast": 0.25,
        "preferred_harmony": "analogous",
        "prompt": "cozy soft knitwear warm layered outfit",
    },
    "streetwear": {
        "target_chroma_range": [0.02, 0.18],
        "target_lightness_contrast": 0.40,
        "preferred_harmony": "high_contrast",
        "prompt": "urban streetwear relaxed layered sneakers outfit",
    },
    "classic": {
        "target_chroma_range": [0.01, 0.10],
        "target_lightness_contrast": 0.35,
        "preferred_harmony": "neutral_anchor",
        "prompt": "timeless classic heritage menswear womenswear outfit",
    },
    "dark_academia": {
        "target_chroma_range": [0.02, 0.11],
        "target_lightness_contrast": 0.28,
        "preferred_harmony": "analogous",
        "prompt": "dark academia tweed wool brown moody tailored outfit",
    },
    "coastal_relaxed": {
        "target_chroma_range": [0.02, 0.13],
        "target_lightness_contrast": 0.22,
        "preferred_harmony": "monochrome",
        "prompt": "coastal relaxed linen blue cream breezy outfit",
    },
}


class MoodCondition:
    condition_id = "mood"
    priority = 40

    def __init__(self, models_dir: str = "./data/models", vision_backend: str = "auto") -> None:
        self.models_dir = models_dir
        self.vision_backend = vision_backend

    def ui_schema(self) -> ConditionUISchema:
        return ConditionUISchema(
            condition_id=self.condition_id,
            title="Mood",
            icon="sparkles",
            json_schema={
                "type": "object",
                "properties": {
                    "mood": {
                        "type": "string",
                        "enum": list(_MOOD_SPECS.keys()),
                        "default": "minimalist",
                    }
                },
            },
            default_value={"mood": "minimalist"},
        )

    async def resolve_context(
        self, raw_params: dict[str, Any], user_context: dict[str, Any]
    ) -> dict[str, Any]:
        mood = str(raw_params.get("mood", "minimalist"))
        if mood not in _MOOD_SPECS:
            mood = "minimalist"
        return {"mood": mood}

    def adjust_slot_policy(
        self, resolved_ctx: dict[str, Any], policy: SlotSchedulePolicy
    ) -> SlotSchedulePolicy:
        return policy

    def allows_garment(
        self, garment: Any, resolved_ctx: dict[str, Any]
    ) -> tuple[bool, str | None]:
        return True, None

    def scoring_directives(self, resolved_ctx: dict[str, Any]) -> dict[str, Any]:
        mood = str(resolved_ctx.get("mood", "minimalist"))
        spec = _MOOD_SPECS.get(mood, _MOOD_SPECS["minimalist"])
        return {
            "mood": mood,
            "target_chroma_range": list(spec["target_chroma_range"]),
            "target_lightness_contrast": float(spec["target_lightness_contrast"]),
            "preferred_harmony": spec["preferred_harmony"],
            "mood_clip_vector": encode_text_context(
                spec["prompt"],
                models_dir=self.models_dir,
                vision_backend=self.vision_backend,
            ),
        }
