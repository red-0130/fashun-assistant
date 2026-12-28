from __future__ import annotations

import hashlib
import os
import threading
from typing import Any, Literal

import numpy as np
from PIL import Image

BodySlot = Literal[
    "headwear",
    "base_top",
    "mid_layer",
    "outerwear",
    "bottom",
    "one_piece",
    "footwear",
    "accessory",
]
PatternLiteral = Literal[
    "solid",
    "heathered_textured",
    "striped",
    "plaid_check",
    "graphic_logo",
    "floral_print",
    "animal_abstract",
]
WeatherTraitLiteral = Literal[
    "water_resistant",
    "windproof",
    "breathable",
    "delicate_suede",
    "open_toe",
    "uv_protective",
]
SeasonLiteral = Literal["spring", "summer", "autumn", "winter"]

SLOT_CATEGORIES: dict[str, tuple[str, ...]] = {
    "headwear": ("cap", "beanie", "bucket_hat", "sun_hat", "beret", "visor"),
    "base_top": (
        "t_shirt",
        "tank_top",
        "polo",
        "dress_shirt",
        "blouse",
        "henley",
        "long_sleeve_tee",
        "bodysuit",
    ),
    "mid_layer": (
        "crewneck_sweater",
        "cardigan",
        "hoodie",
        "sweatshirt",
        "knit_vest",
        "quarter_zip",
        "fleece",
        "overshirt",
    ),
    "outerwear": (
        "blazer",
        "denim_jacket",
        "leather_jacket",
        "bomber",
        "trench_coat",
        "rain_shell",
        "wool_coat",
        "puffer_parka",
    ),
    "bottom": (
        "jeans",
        "chinos",
        "tailored_trousers",
        "cargo_pants",
        "sweatpants",
        "shorts",
        "mini_skirt",
        "midi_maxi_skirt",
    ),
    "one_piece": (
        "casual_dress",
        "cocktail_formal_dress",
        "sweater_dress",
        "jumpsuit",
        "romper",
    ),
    "footwear": (
        "low_top_sneakers",
        "athletic_runners",
        "chelsea_boots",
        "combat_winter_boots",
        "loafers",
        "oxford_derby",
        "heels",
        "sandals",
    ),
    "accessory": (
        "scarf",
        "belt",
        "tote_crossbody_bag",
        "backpack",
        "sunglasses",
        "necktie",
    ),
}

CATEGORY_TO_SLOT: dict[str, str] = {
    cat: slot for slot, cats in SLOT_CATEGORIES.items() for cat in cats
}

PATTERNS: tuple[str, ...] = (
    "solid",
    "heathered_textured",
    "striped",
    "plaid_check",
    "graphic_logo",
    "floral_print",
    "animal_abstract",
)

WEATHER_TRAITS: tuple[str, ...] = (
    "water_resistant",
    "windproof",
    "breathable",
    "delicate_suede",
    "open_toe",
    "uv_protective",
)

SEASONS: tuple[str, ...] = ("spring", "summer", "autumn", "winter")

# (formality, warmth_weight, default_traits)
CATEGORY_DEFAULTS: dict[str, tuple[int, int, tuple[str, ...]]] = {
    # headwear
    "cap": (2, 1, ("uv_protective",)),
    "beanie": (2, 5, ()),
    "bucket_hat": (2, 1, ("uv_protective", "breathable")),
    "sun_hat": (2, 1, ("uv_protective", "breathable")),
    "beret": (3, 3, ()),
    "visor": (1, 1, ("uv_protective", "breathable")),
    # base_top
    "t_shirt": (2, 2, ("breathable",)),
    "tank_top": (1, 1, ("breathable",)),
    "polo": (3, 2, ("breathable",)),
    "dress_shirt": (4, 2, ("breathable",)),
    "blouse": (3, 2, ("breathable",)),
    "henley": (2, 2, ("breathable",)),
    "long_sleeve_tee": (2, 2, ("breathable",)),
    "bodysuit": (3, 2, ()),
    # mid_layer
    "crewneck_sweater": (3, 4, ()),
    "cardigan": (3, 3, ()),
    "hoodie": (2, 3, ()),
    "sweatshirt": (2, 3, ()),
    "knit_vest": (3, 3, ()),
    "quarter_zip": (3, 3, ()),
    "fleece": (2, 4, ("windproof",)),
    "overshirt": (3, 3, ()),
    # outerwear
    "blazer": (4, 3, ()),
    "denim_jacket": (2, 3, ("windproof",)),
    "leather_jacket": (3, 4, ("windproof",)),
    "bomber": (2, 3, ("windproof",)),
    "trench_coat": (4, 3, ("water_resistant", "windproof")),
    "rain_shell": (2, 3, ("water_resistant", "windproof")),
    "wool_coat": (4, 5, ("windproof",)),
    "puffer_parka": (2, 5, ("water_resistant", "windproof")),
    # bottom
    "jeans": (2, 2, ()),
    "chinos": (3, 2, ("breathable",)),
    "tailored_trousers": (4, 2, ()),
    "cargo_pants": (2, 2, ()),
    "sweatpants": (1, 3, ()),
    "shorts": (1, 1, ("breathable",)),
    "mini_skirt": (3, 1, ("breathable",)),
    "midi_maxi_skirt": (3, 2, ("breathable",)),
    # one_piece
    "casual_dress": (3, 2, ("breathable",)),
    "cocktail_formal_dress": (4, 2, ()),
    "sweater_dress": (3, 4, ()),
    "jumpsuit": (3, 2, ()),
    "romper": (2, 1, ("breathable",)),
    # footwear
    "low_top_sneakers": (2, 2, ()),
    "athletic_runners": (1, 2, ("breathable",)),
    "chelsea_boots": (3, 4, ("water_resistant",)),
    "combat_winter_boots": (2, 5, ("water_resistant", "windproof")),
    "loafers": (3, 2, ()),
    "oxford_derby": (5, 2, ()),
    "heels": (4, 1, ()),
    "sandals": (1, 1, ("open_toe", "breathable")),
    # accessory
    "scarf": (3, 4, ()),
    "belt": (3, 1, ()),
    "tote_crossbody_bag": (2, 1, ()),
    "backpack": (2, 1, ()),
    "sunglasses": (2, 1, ("uv_protective",)),
    "necktie": (4, 1, ()),
}

_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
_CANVAS_BG = (242, 242, 242)  # #F2F2F2
_TAU = 0.01

_CACHE_LOCK = threading.Lock()
_CLIP_CACHE: dict[tuple[str, int], tuple[Any, dict[str, np.ndarray]]] = {}
_TEXT_SESSION_CACHE: dict[str, tuple[Any, Any]] = {}
_TEXT_EMB_CACHE: dict[tuple[str, str, str], np.ndarray] = {}


def default_seasons_for_warmth(warmth_weight: int) -> list[str]:
    if warmth_weight <= 2:
        return ["spring", "summer"]
    if warmth_weight == 3:
        return ["spring", "summer", "autumn", "winter"]
    return ["autumn", "winter"]


def _softmax(logits: np.ndarray, tau: float = _TAU) -> np.ndarray:
    scaled = logits / max(tau, 1e-6)
    scaled = scaled - np.max(scaled)
    exp = np.exp(scaled)
    denom = float(np.sum(exp))
    if denom <= 0.0:
        return np.full_like(exp, 1.0 / len(exp))
    return exp / denom


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    if norm <= 1e-12:
        out = np.zeros_like(v, dtype=np.float32)
        if out.size:
            out[0] = 1.0
        return out
    return (v / norm).astype(np.float32)


def _letterbox_clip_image(rgba: Image.Image, size: int = 224) -> np.ndarray:
    src = rgba.convert("RGBA")
    w, h = src.size
    side = max(w, h, 1)
    canvas = Image.new("RGB", (side, side), _CANVAS_BG)
    ox = (side - w) // 2
    oy = (side - h) // 2
    canvas.paste(src, (ox, oy), src)
    resized = canvas.resize((size, size), Image.Resampling.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - _CLIP_MEAN) / _CLIP_STD
    return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)


def _load_clip_artifacts(
    models_dir: str, vision_threads: int
) -> tuple[Any, dict[str, np.ndarray]] | None:
    vision_path = os.path.join(models_dir, "fashionclip_vision.onnx")
    banks_path = os.path.join(models_dir, "prompt_banks.npz")
    if not (os.path.isfile(vision_path) and os.path.isfile(banks_path)):
        return None

    key = (os.path.abspath(models_dir), int(vision_threads))
    with _CACHE_LOCK:
        cached = _CLIP_CACHE.get(key)
        if cached is not None:
            return cached

        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(vision_threads))
        session = ort.InferenceSession(
            vision_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        with np.load(banks_path, allow_pickle=False) as data:
            banks = {
                "category_labels": np.asarray(data["category_labels"]),
                "category_embs": np.asarray(data["category_embs"], dtype=np.float32),
                "pattern_labels": np.asarray(data["pattern_labels"]),
                "pattern_embs": np.asarray(data["pattern_embs"], dtype=np.float32),
            }
        _CLIP_CACHE[key] = (session, banks)
        return _CLIP_CACHE[key]


def _fixture_embedding(cutout_webp: bytes) -> np.ndarray:
    digest = hashlib.sha256(cutout_webp).digest()
    seed = int.from_bytes(digest[:8], "big")
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(512).astype(np.float32)
    return _l2_normalize(vec)


def _build_attrs(
    category: str,
    pattern: str,
    clip_source: str,
) -> dict[str, Any]:
    if category not in CATEGORY_TO_SLOT:
        category = "t_shirt"
    slot = CATEGORY_TO_SLOT[category]
    formality, warmth_weight, default_traits = CATEGORY_DEFAULTS[category]
    if pattern not in PATTERNS:
        pattern = "solid"
    # shortcut: category defaults for formality/warmth/traits/seasons, add CLIP banks if intra-category variance needed
    return {
        "slot": slot,
        "category": category,
        "pattern": pattern,
        "formality": formality,
        "warmth_weight": warmth_weight,
        "weather_traits": list(default_traits),
        "seasons": default_seasons_for_warmth(warmth_weight),
        "clip_source": clip_source,
    }


def _pick_fixture_category(
    allowed_slots: set[str] | None,
    category_hint: str | None,
) -> str:
    if category_hint and category_hint in CATEGORY_TO_SLOT:
        if not allowed_slots or CATEGORY_TO_SLOT[category_hint] in allowed_slots:
            return category_hint
    if allowed_slots:
        for slot in SLOT_CATEGORIES:
            if slot in allowed_slots:
                return SLOT_CATEGORIES[slot][0]
    return "t_shirt"


def classify_garment(
    rgba: Image.Image,
    cutout_webp: bytes,
    *,
    allowed_slots: set[str] | None,
    category_hint: str | None,
    pattern_hint: str,
    pattern_boost: dict[str, float],
    models_dir: str,
    vision_backend: str,
    vision_threads: int,
) -> tuple[np.ndarray, dict[str, Any], float]:
    """Classify RGBA cutout via FashionCLIP ONNX or deterministic fixture fallback."""
    if vision_backend != "fixture":
        loaded = _load_clip_artifacts(models_dir, vision_threads)
        if loaded is not None:
            session, banks = loaded
            inp = _letterbox_clip_image(rgba, size=224)
            input_name = session.get_inputs()[0].name
            outputs = session.run(None, {input_name: inp})
            raw_emb = outputs[0]
            emb = _l2_normalize(raw_emb)

            cat_labels = [str(x) for x in banks["category_labels"].tolist()]
            cat_embs = banks["category_embs"]
            cat_scores = cat_embs @ emb

            valid_indices = [
                i
                for i, lbl in enumerate(cat_labels)
                if lbl in CATEGORY_TO_SLOT
                and (not allowed_slots or CATEGORY_TO_SLOT[lbl] in allowed_slots)
            ]
            if not valid_indices:
                valid_indices = [
                    i for i, lbl in enumerate(cat_labels) if lbl in CATEGORY_TO_SLOT
                ]

            if category_hint and category_hint in cat_labels:
                hint_idx = cat_labels.index(category_hint)
                if hint_idx in valid_indices:
                    cat_scores = cat_scores.copy()
                    cat_scores[hint_idx] += 0.08

            sub_scores = cat_scores[valid_indices]
            sub_probs = _softmax(sub_scores, tau=_TAU)
            best_pos = int(np.argmax(sub_probs))
            best_cat = cat_labels[valid_indices[best_pos]]
            p_top1 = float(sub_probs[best_pos])

            pat_labels = [str(x) for x in banks["pattern_labels"].tolist()]
            pat_embs = banks["pattern_embs"]
            pat_scores = (pat_embs @ emb).copy()
            for i, lbl in enumerate(pat_labels):
                if lbl in pattern_boost:
                    pat_scores[i] += float(pattern_boost[lbl])
            pat_probs = _softmax(pat_scores, tau=_TAU)
            best_pat = pat_labels[int(np.argmax(pat_probs))]

            return emb, _build_attrs(best_cat, best_pat, "fashionclip_onnx"), p_top1

    emb = _fixture_embedding(cutout_webp)
    category = _pick_fixture_category(allowed_slots, category_hint)
    pattern = pattern_hint if pattern_hint in PATTERNS else "solid"
    return emb, _build_attrs(category, pattern, "fixture"), 0.72


def _fixture_text_embedding(text: str) -> np.ndarray:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big")
    rng = np.random.default_rng(seed)
    return _l2_normalize(rng.standard_normal(512).astype(np.float32))


def _load_text_artifacts(models_dir: str) -> tuple[Any, Any] | None:
    text_path = os.path.join(models_dir, "fashionclip_text.onnx")
    tok_path = os.path.join(models_dir, "tokenizer.json")
    if not (os.path.isfile(text_path) and os.path.isfile(tok_path)):
        return None
    key = os.path.abspath(models_dir)
    cached = _TEXT_SESSION_CACHE.get(key)
    if cached is not None:
        return cached
    import onnxruntime as ort
    from tokenizers import Tokenizer

    session = ort.InferenceSession(text_path, providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(tok_path)
    tokenizer.enable_truncation(max_length=77)
    tokenizer.enable_padding(length=77, pad_id=0)
    _TEXT_SESSION_CACHE[key] = (session, tokenizer)
    return _TEXT_SESSION_CACHE[key]


def encode_text_context(
    text: str, *, models_dir: str, vision_backend: str
) -> np.ndarray:
    """Return cached L2-normalized 512-d float32 embedding for a text context."""
    cache_key = (os.path.abspath(models_dir), vision_backend, text)
    with _CACHE_LOCK:
        cached = _TEXT_EMB_CACHE.get(cache_key)
        if cached is not None:
            return cached

        vec: np.ndarray | None = None
        if vision_backend != "fixture":
            loaded = _load_text_artifacts(models_dir)
            if loaded is not None:
                session, tokenizer = loaded
                encoded = tokenizer.encode(text)
                input_ids = np.asarray([encoded.ids], dtype=np.int64)
                feed: dict[str, Any] = {}
                input_names = {inp.name for inp in session.get_inputs()}
                if "input_ids" in input_names:
                    feed["input_ids"] = input_ids
                else:
                    first = session.get_inputs()[0].name
                    feed[first] = input_ids
                if "attention_mask" in input_names:
                    feed["attention_mask"] = np.asarray(
                        [encoded.attention_mask], dtype=np.int64
                    )
                raw = session.run(None, feed)[0]
                vec = _l2_normalize(raw)

        if vec is None:
            vec = _fixture_text_embedding(text)
        vec.setflags(write=False)
        _TEXT_EMB_CACHE[cache_key] = vec
        return vec
