from __future__ import annotations

import time
from typing import Any

import httpx

from app.plugins.protocols import ConditionUISchema, SlotSchedulePolicy

_CACHE_TTL_SEC = 1800.0
_SNOW_CODES = frozenset({71, 73, 75, 77, 85, 86})
_RAIN_CODES = frozenset(
    {51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99}
)
_DEFAULT_WEATHER: dict[str, Any] = {
    "mode": "preset",
    "temp_c": 20.0,
    "precip": "none",
    "windy": False,
}


def _grid_key(lat: float, lon: float) -> tuple[float, float]:
    return (round(round(lat / 0.05) * 0.05, 4), round(round(lon / 0.05) * 0.05, 4))


def _target_warmth(temp_c: float) -> float:
    if temp_c >= 27:
        return 1.5
    if temp_c >= 20:
        return 2.2
    if temp_c >= 14:
        return 4.2
    if temp_c >= 7:
        return 6.5
    return 8.5


def _parse_open_meteo(data: dict[str, Any]) -> dict[str, Any]:
    cur = data.get("current") or {}
    temp_c = float(cur["temperature_2m"])
    snowfall = float(cur.get("snowfall") or 0.0)
    rain = float(cur.get("rain") or 0.0)
    precipitation = float(cur.get("precipitation") or 0.0)
    code = int(cur.get("weather_code") or 0)
    wind_kmh = float(cur.get("wind_speed_10m") or 0.0)

    if snowfall > 0 or code in _SNOW_CODES:
        precip = "snow"
    elif rain > 0 or precipitation > 0 or code in _RAIN_CODES:
        precip = "rain"
    else:
        precip = "none"

    return {
        "temp_c": temp_c,
        "precip": precip,
        "windy": wind_kmh >= 25.0,
        "source": "open_meteo",
    }


class WeatherCondition:
    condition_id = "weather"
    priority = 20

    def __init__(
        self,
        open_meteo_url: str = "https://api.open-meteo.com/v1/forecast",
        timeout_sec: float = 3.0,
        cache_ttl_sec: float = _CACHE_TTL_SEC,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.open_meteo_url = open_meteo_url
        self.timeout_sec = timeout_sec
        self.cache_ttl_sec = cache_ttl_sec
        self._transport = transport
        self._cache: dict[tuple[float, float], tuple[float, dict[str, Any]]] = {}

    def ui_schema(self) -> ConditionUISchema:
        return ConditionUISchema(
            condition_id=self.condition_id,
            title="Weather",
            icon="cloud-sun",
            json_schema={
                "type": "object",
                "properties": {
                    "mode": {
                        "type": "string",
                        "enum": ["preset", "live"],
                        "default": "preset",
                    },
                    "lat": {"type": "number", "minimum": -90, "maximum": 90},
                    "lon": {"type": "number", "minimum": -180, "maximum": 180},
                    "temp_c": {"type": "number", "default": 20.0},
                    "precip": {
                        "type": "string",
                        "enum": ["none", "rain", "snow"],
                        "default": "none",
                    },
                    "windy": {"type": "boolean", "default": False},
                },
            },
            default_value=dict(_DEFAULT_WEATHER),
        )

    def _fallback_preset(self, raw_params: dict[str, Any]) -> dict[str, Any]:
        precip = str(raw_params.get("precip", "none"))
        if precip not in ("none", "rain", "snow"):
            precip = "none"
        return {
            "mode": "preset",
            "temp_c": float(raw_params.get("temp_c", 20.0)),
            "precip": precip,
            "windy": bool(raw_params.get("windy", False)),
            "source": "fallback_preset",
        }

    async def resolve_context(
        self, raw_params: dict[str, Any], user_context: dict[str, Any]
    ) -> dict[str, Any]:
        mode = str(raw_params.get("mode", "preset"))
        if mode != "live":
            precip = str(raw_params.get("precip", "none"))
            if precip not in ("none", "rain", "snow"):
                precip = "none"
            return {
                "mode": "preset",
                "temp_c": float(raw_params.get("temp_c", 20.0)),
                "precip": precip,
                "windy": bool(raw_params.get("windy", False)),
                "source": "preset",
            }

        lat = raw_params.get("lat")
        lon = raw_params.get("lon")
        if lat is None:
            lat = user_context.get("default_lat")
        if lon is None:
            lon = user_context.get("default_lon")
        if lat is None or lon is None:
            return self._fallback_preset(raw_params)

        key = _grid_key(float(lat), float(lon))
        now = time.monotonic()
        cached = self._cache.get(key)
        if cached is not None and (now - cached[0]) < self.cache_ttl_sec:
            return {"mode": "live", **cached[1]}

        params = {
            "latitude": key[0],
            "longitude": key[1],
            "current": "temperature_2m,precipitation,rain,snowfall,weather_code,wind_speed_10m",
        }
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_sec, transport=self._transport
            ) as client:
                resp = await client.get(self.open_meteo_url, params=params)
                resp.raise_for_status()
                parsed = _parse_open_meteo(resp.json())
        except Exception:
            return self._fallback_preset(raw_params)

        self._cache[key] = (now, parsed)
        return {"mode": "live", **parsed}

    def adjust_slot_policy(
        self, resolved_ctx: dict[str, Any], policy: SlotSchedulePolicy
    ) -> SlotSchedulePolicy:
        temp_c = float(resolved_ctx.get("temp_c", 20.0))
        precip = str(resolved_ctx.get("precip", "none"))
        windy = bool(resolved_ctx.get("windy", False))

        policy.target_torso_warmth = _target_warmth(temp_c)
        policy.warmth_tolerance = 1.5

        if temp_c >= 27:
            if precip == "none" and not windy:
                policy.forbidden_slots.update({"mid_layer", "outerwear"})
                policy.required_slots.discard("mid_layer")
                policy.required_slots.discard("outerwear")
            policy.optional_slots.update({"headwear", "accessory"})
        elif temp_c >= 20:
            if precip in ("rain", "snow") and temp_c < 22:
                policy.required_slots.add("outerwear")
                policy.forbidden_slots.discard("outerwear")
            else:
                policy.optional_slots.add("outerwear")
            policy.optional_slots.update({"mid_layer", "headwear", "accessory"})
        elif temp_c >= 14:
            if precip != "none" or windy:
                policy.required_slots.add("outerwear")
                policy.forbidden_slots.discard("outerwear")
            else:
                policy.optional_slots.add("outerwear")
            policy.optional_slots.update({"mid_layer", "headwear", "accessory"})
        else:
            # Cold (<14°C) and freezing (<7°C): require outerwear, keep layers optional
            policy.required_slots.add("outerwear")
            policy.forbidden_slots.discard("outerwear")
            policy.optional_slots.update({"mid_layer", "headwear", "accessory"})

        return policy

    def allows_garment(
        self, garment: Any, resolved_ctx: dict[str, Any]
    ) -> tuple[bool, str | None]:
        traits = set(getattr(garment, "weather_traits_json", None) or ())
        precip = str(resolved_ctx.get("precip", "none"))
        temp_c = float(resolved_ctx.get("temp_c", 20.0))

        if precip in ("rain", "snow"):
            if "delicate_suede" in traits:
                return False, "delicate_suede_in_precipitation"
            if "open_toe" in traits:
                return False, "open_toe_in_precipitation"
        if temp_c < 14 and "open_toe" in traits:
            return False, "open_toe_in_cold_weather"
        return True, None

    def scoring_directives(self, resolved_ctx: dict[str, Any]) -> dict[str, Any]:
        temp_c = float(resolved_ctx.get("temp_c", 20.0))
        precip = str(resolved_ctx.get("precip", "none"))
        windy = bool(resolved_ctx.get("windy", False))
        return {
            "target_torso_warmth": _target_warmth(temp_c),
            "warmth_tolerance": 1.5,
            "temp_c": temp_c,
            "precip": precip,
            "windy": windy,
            "prefer_water_resistant": precip in ("rain", "snow"),
            "prefer_breathable": temp_c >= 26,
        }
