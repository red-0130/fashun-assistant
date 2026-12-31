"""Download and verify quantized ONNX vision models, then compile CLIP prompt banks."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import httpx
import numpy as np

MODELS: tuple[tuple[str, str, str], ...] = (
    (
        "segformer_b2_clothes.onnx",
        "https://huggingface.co/Xenova/segformer_b2_clothes/resolve/cb6ac44e641faa309f29561c1afe08d87ef52631/onnx/model_quantized.onnx",
        "2b18fbdd196a7ee12702c2fceaa6f812fe70d1154573a43bd62667b9157ee48d",
    ),
    (
        "birefnet_lite.onnx",
        "https://huggingface.co/senty-au/BiRefNet_lite-ONNX-dynamic/resolve/173d635935b93839608b9b9039da8d1d212471e9/onnx/model.onnx",
        "1e0da42f0fde010e32e938bad388457ecefe35806fde9d923421997861ae9391",
    ),
    (
        "fashionclip_vision.onnx",
        "https://huggingface.co/Marqo/marqo-fashionCLIP/resolve/44f4c655124ed71e90cbf528d82f508d69d8a81b/onnx/vision_model_quantized.onnx",
        "ffd9b2a43e4221a1252f08bd1ecb327a873f793aa118549c2bc4a8401ba41b48",
    ),
    (
        "fashionclip_text.onnx",
        "https://huggingface.co/Marqo/marqo-fashionCLIP/resolve/44f4c655124ed71e90cbf528d82f508d69d8a81b/onnx/text_model_quantized.onnx",
        "2a941099c0a03b7b5535eb5e541c76170a821c1ba19169e95cf137fe064d4d3c",
    ),
    (
        "tokenizer.json",
        "https://huggingface.co/Marqo/marqo-fashionCLIP/resolve/44f4c655124ed71e90cbf528d82f508d69d8a81b/tokenizer.json",
        "d2c22662278b8c26ed9ffb46428534fdda1a9f60de2fbec87b2c4377e775d1ac",
    ),
)

# Canonical SPEC §3.1 category labels (57 items across 8 BodySlots)
CATEGORY_LABELS: tuple[str, ...] = (
    # headwear
    "cap", "beanie", "bucket_hat", "sun_hat", "beret", "visor",
    # base_top
    "t_shirt", "tank_top", "polo", "dress_shirt", "blouse", "henley", "long_sleeve_tee", "bodysuit",
    # mid_layer
    "crewneck_sweater", "cardigan", "hoodie", "sweatshirt", "knit_vest", "quarter_zip", "fleece", "overshirt",
    # outerwear
    "blazer", "denim_jacket", "leather_jacket", "bomber", "trench_coat", "rain_shell", "wool_coat", "puffer_parka",
    # bottom
    "jeans", "chinos", "tailored_trousers", "cargo_pants", "sweatpants", "shorts", "mini_skirt", "midi_maxi_skirt",
    # one_piece
    "casual_dress", "cocktail_formal_dress", "sweater_dress", "jumpsuit", "romper",
    # footwear
    "low_top_sneakers", "athletic_runners", "chelsea_boots", "combat_winter_boots", "loafers", "oxford_derby", "heels", "sandals",
    # accessory
    "scarf", "belt", "tote_crossbody_bag", "backpack", "sunglasses", "necktie",
)

# Canonical SPEC §3.2 pattern labels (7)
PATTERN_LABELS: tuple[str, ...] = (
    "solid",
    "heathered_textured",
    "striped",
    "plaid_check",
    "graphic_logo",
    "floral_print",
    "animal_abstract",
)

TEMPLATES: tuple[str, ...] = (
    "a studio product photo of {desc}",
    "a flat lay clothing photo of {desc}",
    "a close-up photo of {desc} apparel",
    "{desc}, clothing item",
)

CONTEXT_LENGTH = 77


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_verified(dest_dir: Path, filename: str, url: str, expected_sha: str) -> Path:
    target = dest_dir / filename
    if target.exists() and sha256_file(target) == expected_sha:
        print(f"[skip] {filename} already verified")
        return target

    part = dest_dir / f"{filename}.part"
    print(f"[fetch] {filename} <- {url}")
    h = hashlib.sha256()
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
        resp.raise_for_status()
        with part.open("wb") as f:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                f.write(chunk)
                h.update(chunk)

    actual = h.hexdigest()
    if actual != expected_sha:
        part.unlink(missing_ok=True)
        raise ValueError(f"SHA-256 mismatch for {filename}: expected {expected_sha}, got {actual}")

    os.replace(part, target)
    print(f"[ok] {filename} ({target.stat().st_size} bytes)")
    return target


def _encode_labels(session, tokenizer, labels: tuple[str, ...]) -> np.ndarray:
    input_names = {i.name for i in session.get_inputs()}
    pad_id = tokenizer.token_to_id("<|endoftext|>") or 0
    rows: list[np.ndarray] = []

    for label in labels:
        desc = label.replace("_", " ")
        prompts = [tmpl.format(desc=desc) for tmpl in TEMPLATES]
        input_ids = np.full((len(prompts), CONTEXT_LENGTH), pad_id, dtype=np.int64)
        attention_mask = np.zeros((len(prompts), CONTEXT_LENGTH), dtype=np.int64)
        for i, text in enumerate(prompts):
            enc = tokenizer.encode(text)
            ids = enc.ids[:CONTEXT_LENGTH]
            input_ids[i, : len(ids)] = ids
            attention_mask[i, : len(ids)] = 1

        feed = {"input_ids": input_ids}
        if "attention_mask" in input_names:
            feed["attention_mask"] = attention_mask

        outputs = session.run(None, feed)
        emb = np.asarray(outputs[0], dtype=np.float32)
        if emb.ndim == 3:
            emb = emb[:, 0, :]
        norms = np.linalg.norm(emb, axis=-1, keepdims=True)
        emb = emb / np.maximum(norms, 1e-12)
        mean_emb = emb.mean(axis=0)
        mean_emb /= max(float(np.linalg.norm(mean_emb)), 1e-12)
        rows.append(mean_emb.astype(np.float32))

    return np.stack(rows, axis=0)


def compile_prompt_banks(dest_dir: Path) -> Path:
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tok_path = dest_dir / "tokenizer.json"
    text_model = dest_dir / "fashionclip_text.onnx"
    out_path = dest_dir / "prompt_banks.npz"

    tokenizer = Tokenizer.from_file(str(tok_path)).compile()
    sess = ort.InferenceSession(str(text_model), providers=["CPUExecutionProvider"])

    cat_embs = _encode_labels(sess, tokenizer, CATEGORY_LABELS)
    pat_embs = _encode_labels(sess, tokenizer, PATTERN_LABELS)

    tmp_out = dest_dir / "prompt_banks.npz.part"
    with tmp_out.open("wb") as f:
        np.savez(
            f,
            category_labels=np.array(CATEGORY_LABELS),
            category_embs=cat_embs,
            pattern_labels=np.array(PATTERN_LABELS),
            pattern_embs=pat_embs,
        )
    os.replace(tmp_out, out_path)
    print(f"[ok] prompt_banks.npz (categories={len(CATEGORY_LABELS)}, patterns={len(PATTERN_LABELS)})")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download ONNX vision models and compile CLIP prompt banks.")
    parser.add_argument("--dir", type=Path, default=Path("./data/models"), help="Destination models directory")
    args = parser.parse_args()

    dest_dir: Path = args.dir
    dest_dir.mkdir(parents=True, exist_ok=True)
    for filename, url, sha in MODELS:
        download_verified(dest_dir, filename, url, sha)
    compile_prompt_banks(dest_dir)


if __name__ == "__main__":
    main()
