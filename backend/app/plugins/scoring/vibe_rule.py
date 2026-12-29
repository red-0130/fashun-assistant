"""FashionCLIP visual and mood embedding affinity rule (SPEC §7.2.4)."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.plugins.protocols import RuleScore

NEUTRAL_SCORE = 72.5


def scale_cosine(cos_val: float) -> float:
    """Fixture-safe piecewise linear cosine mapping (confirmed Decision 1)."""
    if cos_val >= 0.55:
        raw = 50.0 + ((cos_val - 0.55) / 0.30) * 45.0
    else:
        raw = 35.0 + ((cos_val + 0.25) / 0.80) * 15.0
    return max(20.0, min(100.0, raw))


def _normalize(vec: Any) -> np.ndarray | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    if arr.size == 0:
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8 or not np.isfinite(norm):
        return None
    return arr / norm


def _resolve_context_vector(directives: dict[str, Any]) -> np.ndarray | None:
    vecs: list[np.ndarray] = []
    for key in ("mood_clip_vector", "context_clip_vector"):
        normed = _normalize(directives.get(key))
        if normed is not None:
            vecs.append(normed)
    if not vecs:
        return None
    if len(vecs) == 1:
        return vecs[0]
    return _normalize(np.mean(vecs, axis=0))


def _compute(
    items_by_slot: dict[str, Any],
    directives: dict[str, Any],
    reasons: list[str] | None = None,
) -> float:
    items = [it for it in items_by_slot.values() if it is not None]
    if not items:
        return NEUTRAL_SCORE

    normed_embs: list[np.ndarray] = []
    pair_cos_values: list[float] = []

    for it in items:
        n = _normalize(getattr(it, "embedding", None))
        if n is not None:
            normed_embs.append(n)
    for i in range(len(normed_embs)):
        for j in range(i + 1, len(normed_embs)):
            pair_cos_values.append(float(np.dot(normed_embs[i], normed_embs[j])))

    if pair_cos_values:
        mean_pair = sum(pair_cos_values) / len(pair_cos_values)
        s_pair = scale_cosine(mean_pair)
        if reasons is not None:
            reasons.append(f"Pairwise CLIP similarity {mean_pair:.2f} -> {s_pair:.1f}")
    else:
        s_pair = NEUTRAL_SCORE
        if reasons is not None:
            reasons.append("Neutral vibe fallback (insufficient non-zero embeddings)")

    v_ctx = _resolve_context_vector(directives)
    if v_ctx is not None and normed_embs:
        mean_emb = _normalize(np.mean(normed_embs, axis=0))
        if mean_emb is not None and mean_emb.shape == v_ctx.shape:
            ctx_cos = float(np.dot(mean_emb, v_ctx))
            s_ctx = scale_cosine(ctx_cos)
            score = 0.5 * s_pair + 0.5 * s_ctx
            if reasons is not None:
                reasons.append(f"Context vibe alignment {ctx_cos:.2f} -> {s_ctx:.1f}")
            return max(20.0, min(100.0, score))

    return max(20.0, min(100.0, s_pair))


class _PreparedVibeRule:
    rule_id: str = "vibe"
    default_weight: float = 0.25

    def __init__(self, garments: list[Any], directives: dict[str, Any]) -> None:
        self.index_by_id: dict[Any, int] = {}
        self.zero_mask_list: list[bool] = []
        self.cos_rows: list[list[float]] = []
        self.ctx_cos_list: list[float] | None = None

        n = len(garments)
        if n == 0:
            return

        dim = 512
        for g in garments:
            emb = getattr(g, "embedding", None)
            if emb is not None:
                dim = len(emb)
                break

        mat = np.zeros((n, dim), dtype=np.float32)
        zero_mask = np.ones((n,), dtype=bool)
        for i, g in enumerate(garments):
            self.index_by_id[getattr(g, "id", None)] = i
            emb = getattr(g, "embedding", None)
            if emb is None:
                continue
            arr = np.asarray(emb, dtype=np.float32)
            if arr.shape != (dim,):
                continue
            norm = float(np.linalg.norm(arr))
            if norm > 1e-8 and np.isfinite(norm):
                mat[i] = arr / norm
                zero_mask[i] = False

        self.zero_mask_list = zero_mask.tolist()
        self.cos_rows = (mat @ mat.T).tolist()
        v_ctx = _resolve_context_vector(directives)
        if v_ctx is not None and v_ctx.shape == (dim,):
            self.ctx_cos_list = (mat @ v_ctx).tolist()

    def unary_score(self, garment: Any) -> float:
        if self.ctx_cos_list is None:
            return 0.0
        idx = self.index_by_id.get(getattr(garment, "id", None))
        if idx is None or self.zero_mask_list[idx]:
            return 0.0
        return float(self.ctx_cos_list[idx]) * 25.0

    def score_fast(self, items_by_slot: dict[str, Any], directives: dict[str, Any]) -> float:
        idx_map = self.index_by_id
        zm = self.zero_mask_list
        valid_idx: list[int] = []
        for it in items_by_slot.values():
            if it is None:
                continue
            gid = getattr(it, "id", None)
            idx = idx_map.get(gid)
            if idx is None:
                return _compute(items_by_slot, directives, reasons=None)
            if not zm[idx]:
                valid_idx.append(idx)

        m = len(valid_idx)
        if m == 0:
            return NEUTRAL_SCORE
        if m == 1:
            s_pair = NEUTRAL_SCORE
            pair_sum = 0.0
        else:
            pair_sum = 0.0
            pairs = 0
            cos_rows = self.cos_rows
            for i in range(m):
                row_i = cos_rows[valid_idx[i]]
                for j in range(i + 1, m):
                    pair_sum += row_i[valid_idx[j]]
                    pairs += 1
            s_pair = scale_cosine(pair_sum / pairs)

        ctx_list = self.ctx_cos_list
        if ctx_list is None:
            return max(20.0, min(100.0, s_pair))

        norm_sq = m + 2.0 * pair_sum
        if norm_sq <= 1e-12:
            return max(20.0, min(100.0, s_pair))
        ctx_sum = 0.0
        for idx in valid_idx:
            ctx_sum += ctx_list[idx]
        cos_ctx = ctx_sum / (norm_sq ** 0.5)
        return max(20.0, min(100.0, 0.5 * s_pair + 0.5 * scale_cosine(cos_ctx)))

    def evaluate(self, items_by_slot: dict[str, Any], directives: dict[str, Any]) -> RuleScore:
        reasons: list[str] = []
        score = _compute(items_by_slot, directives, reasons=reasons)
        return RuleScore(
            rule_id=self.rule_id,
            score=score,
            weight=self.default_weight,
            reasons=reasons,
        )


class VibeAffinityRule:
    rule_id: str = "vibe"
    default_weight: float = 0.25

    def prepare(self, garments: list[Any], directives: dict[str, Any]) -> _PreparedVibeRule:
        return _PreparedVibeRule(garments, directives)

    def score_fast(
        self,
        items_by_slot: dict[str, Any],
        directives: dict[str, Any],
    ) -> float:
        return _compute(
            items_by_slot,
            directives,
            reasons=None,
        )

    def evaluate(self, items_by_slot: dict[str, Any], directives: dict[str, Any]) -> RuleScore:
        reasons: list[str] = []
        score = _compute(items_by_slot, directives, reasons=reasons)
        return RuleScore(
            rule_id=self.rule_id,
            score=score,
            weight=self.default_weight,
            reasons=reasons,
        )
