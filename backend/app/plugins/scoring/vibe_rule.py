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
    cos_matrix: np.ndarray | None = None,
    id_to_idx: dict[Any, int] | None = None,
) -> float:
    items = [it for it in items_by_slot.values() if it is not None]
    if not items:
        return NEUTRAL_SCORE

    normed_embs: list[np.ndarray] = []
    pair_cos_values: list[float] = []

    use_matrix = cos_matrix is not None and id_to_idx is not None
    if use_matrix:
        assert cos_matrix is not None and id_to_idx is not None
        indices: list[int] = []
        for it in items:
            gid = getattr(it, "id", None)
            if gid in id_to_idx:
                indices.append(id_to_idx[gid])
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                pair_cos_values.append(float(cos_matrix[indices[i], indices[j]]))
    else:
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
    if v_ctx is not None:
        if not normed_embs and use_matrix:
            for it in items:
                n = _normalize(getattr(it, "embedding", None))
                if n is not None:
                    normed_embs.append(n)
        if normed_embs:
            mean_emb = _normalize(np.mean(normed_embs, axis=0))
            if mean_emb is not None and mean_emb.shape == v_ctx.shape:
                ctx_cos = float(np.dot(mean_emb, v_ctx))
                s_ctx = scale_cosine(ctx_cos)
                score = 0.5 * s_pair + 0.5 * s_ctx
                if reasons is not None:
                    reasons.append(f"Context vibe alignment {ctx_cos:.2f} -> {s_ctx:.1f}")
                return max(20.0, min(100.0, score))

    return max(20.0, min(100.0, s_pair))


class VibeAffinityRule:
    rule_id: str = "vibe"
    default_weight: float = 0.25

    def score_fast(
        self,
        items_by_slot: dict[str, Any],
        directives: dict[str, Any],
        *,
        cos_matrix: np.ndarray | None = None,
        id_to_idx: dict[Any, int] | None = None,
    ) -> float:
        return _compute(
            items_by_slot,
            directives,
            reasons=None,
            cos_matrix=cos_matrix,
            id_to_idx=id_to_idx,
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
