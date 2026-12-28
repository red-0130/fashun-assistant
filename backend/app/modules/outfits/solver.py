from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel

CORE_SLOTS = ("base_top", "bottom", "one_piece", "outerwear")
LAYER_ORDER: dict[str, int] = {
    "headwear": 1,
    "base_top": 2,
    "one_piece": 2,
    "mid_layer": 3,
    "outerwear": 4,
    "bottom": 5,
    "footwear": 6,
    "accessory": 7,
}
_SEPARATES_ORDER = (
    "base_top",
    "bottom",
    "footwear",
    "mid_layer",
    "outerwear",
    "headwear",
    "accessory",
)
_ONE_PIECE_ORDER = (
    "one_piece",
    "footwear",
    "mid_layer",
    "outerwear",
    "headwear",
    "accessory",
)
_BULKY_MID_CATEGORIES = frozenset({"hoodie", "sweatshirt", "fleece", "overshirt"})
_TORSO_SLOTS = frozenset({"base_top", "one_piece", "mid_layer", "outerwear"})

TOP_K_PER_SLOT = 18
BEAM_WIDTH = 40
MMR_OVERLAP_THRESHOLD = 0.60
MMR_PENALTY_FACTOR = 12.0


class SolverValidationError(ValueError):
    """Raised when anchor locking or solver inputs are structurally invalid."""


class EmptySlotGap(BaseModel):
    slot: str
    reason: str


class SolvedOutfit(BaseModel):
    items_by_slot: dict[str, Any]
    total_score: float
    score_breakdown: dict[str, dict[str, Any]]
    is_complete: bool
    template: str

    model_config = {"arbitrary_types_allowed": True}


class SolverResult(BaseModel):
    outfits: list[SolvedOutfit]
    closet_gaps: list[EmptySlotGap]
    resolved_conditions: dict[str, dict[str, Any]]
    resolved_weather: dict[str, Any] | None = None

    model_config = {"arbitrary_types_allowed": True}


def _layering_allowed(outer: Any, mid: Any, *, both_locked: bool = False) -> bool:
    if both_locked:
        return True
    if getattr(outer, "warmth_weight", 0) < getattr(mid, "warmth_weight", 0) - 1:
        return False
    if getattr(outer, "category", "") == "blazer" and getattr(mid, "category", "") in _BULKY_MID_CATEGORIES:
        return False
    return True


def _validate_anchors(anchors: list[Any]) -> dict[str, Any]:
    anchored: dict[str, Any] = {}
    for g in anchors:
        slot = str(g.slot)
        if slot in anchored:
            raise SolverValidationError(f"Multiple anchors locked in slot '{slot}'")
        anchored[slot] = g

    if "one_piece" in anchored and ("base_top" in anchored or "bottom" in anchored):
        raise SolverValidationError("Cannot lock one_piece together with base_top or bottom")
    return anchored


def _scale_vibe_cos(cos_val: float) -> float:
    if cos_val >= 0.55:
        score = 50.0 + (cos_val - 0.55) / 0.30 * 45.0
    else:
        score = 35.0 + (cos_val + 0.25) / 0.80 * 15.0
    return float(max(20.0, min(100.0, score)))


def _normalize_vec(vec: Any) -> np.ndarray | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return None
    return arr / norm


def _slot_policy_copy(raw: Any) -> tuple[set[str], set[str], set[str], float | None, float]:
    return (
        set(getattr(raw, "required_slots", set()) or set()),
        set(getattr(raw, "optional_slots", set()) or set()),
        set(getattr(raw, "forbidden_slots", set()) or set()),
        getattr(raw, "target_torso_warmth", None),
        float(getattr(raw, "warmth_tolerance", 1.5) or 1.5),
    )


def _rule_score_to_dict(rs: Any, rule: Any) -> dict[str, Any]:
    if isinstance(rs, dict):
        return {
            "rule_id": rs.get("rule_id", rule.rule_id),
            "score": float(rs.get("score", 0.0)),
            "weight": float(rs.get("weight", rule.default_weight)),
            "reasons": list(rs.get("reasons", [])),
        }
    return {
        "rule_id": str(getattr(rs, "rule_id", rule.rule_id)),
        "score": float(getattr(rs, "score", 0.0)),
        "weight": float(getattr(rs, "weight", rule.default_weight)),
        "reasons": list(getattr(rs, "reasons", [])),
    }


class _PrecomputedEmbeddings:
    def __init__(self, garments: list[Any], ctx_vec: np.ndarray | None) -> None:
        self.index_by_id: dict[Any, int] = {}
        n = len(garments)
        if n == 0:
            self.cos_matrix = np.zeros((0, 0), dtype=np.float32)
            self.zero_mask = np.zeros((0,), dtype=bool)
            self.ctx_cos: np.ndarray | None = None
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
            self.index_by_id[g.id] = i
            emb = getattr(g, "embedding", None)
            if emb is None:
                continue
            arr = np.asarray(emb, dtype=np.float32)
            if arr.shape != (dim,):
                continue
            norm = float(np.linalg.norm(arr))
            if norm > 1e-8:
                mat[i] = arr / norm
                zero_mask[i] = False

        self.cos_matrix = mat @ mat.T
        self.cos_rows: list[list[float]] = self.cos_matrix.tolist()
        self.zero_mask_list: list[bool] = zero_mask.tolist()
        self.ctx_cos_list: list[float] | None = (mat @ ctx_vec).tolist() if ctx_vec is not None else None
        self.zero_mask = zero_mask
        self.mat = mat
        self.ctx_cos = (mat @ ctx_vec) if ctx_vec is not None else None

    def vibe_fast_indices(self, valid_idx: list[int]) -> float:
        m = len(valid_idx)
        if m == 0:
            return 72.5
        if m == 1:
            s_pair = 72.5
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
            s_pair = _scale_vibe_cos(pair_sum / pairs)

        ctx_list = self.ctx_cos_list
        if ctx_list is None:
            return s_pair

        norm_sq = m + 2.0 * pair_sum
        if norm_sq <= 1e-12:
            return s_pair
        ctx_sum = 0.0
        for idx in valid_idx:
            ctx_sum += ctx_list[idx]
        cos_ctx = ctx_sum / (norm_sq ** 0.5)
        return 0.5 * s_pair + 0.5 * _scale_vibe_cos(cos_ctx)

    def vibe_fast(self, item_ids: list[Any]) -> float:
        idx_map = self.index_by_id
        zm = self.zero_mask_list
        valid_idx = [idx_map[gid] for gid in item_ids if not zm[idx_map[gid]]]
        return self.vibe_fast_indices(valid_idx)


class OutfitSolver:
    """Two-stage combinatorial outfit solver with anchor locking, gap detection, and MMR."""

    def __init__(self, registry: Any) -> None:
        self.registry = registry

    async def _resolve_conditions(
        self,
        raw_conditions: dict[str, Any],
        user_context: dict[str, Any],
    ) -> tuple[dict[str, dict[str, Any]], Any, dict[str, Any]]:
        from app.plugins.protocols import SlotSchedulePolicy

        policy = SlotSchedulePolicy()
        resolved_all: dict[str, dict[str, Any]] = {}
        directives: dict[str, Any] = {}

        for plugin in self.registry.conditions:
            cid = plugin.condition_id
            raw_params = raw_conditions.get(cid)
            if raw_params is None:
                raw_params = dict(plugin.ui_schema().default_value)
            ctx = await plugin.resolve_context(raw_params, user_context)
            resolved_all[cid] = ctx
            policy = plugin.adjust_slot_policy(ctx, policy)
            directives.update(plugin.scoring_directives(ctx))

        if policy.target_torso_warmth is not None:
            directives.setdefault("target_torso_warmth", policy.target_torso_warmth)
            directives.setdefault("warmth_tolerance", policy.warmth_tolerance)

        return resolved_all, policy, directives

    def _filter_garments(
        self,
        garments: list[Any],
        resolved_all: dict[str, dict[str, Any]],
    ) -> dict[str, list[Any]]:
        pools: dict[str, list[Any]] = {}
        plugins = self.registry.conditions
        for g in garments:
            allowed = True
            for plugin in plugins:
                ok, _reason = plugin.allows_garment(g, resolved_all[plugin.condition_id])
                if not ok:
                    allowed = False
                    break
            if allowed:
                pools.setdefault(str(g.slot), []).append(g)
        return pools

    def _unary_score(
        self,
        garment: Any,
        directives: dict[str, Any],
        emb_cache: _PrecomputedEmbeddings,
    ) -> float:
        score = 0.0
        target_f = directives.get("target_formality")
        if target_f is not None:
            score -= abs(float(garment.formality) - float(target_f)) * 8.0

        traits = set(getattr(garment, "weather_traits_json", None) or ())
        if directives.get("prefer_water_resistant") and "water_resistant" in traits:
            score += 8.0
        if directives.get("prefer_breathable") and "breathable" in traits:
            score += 8.0

        target_w = directives.get("target_torso_warmth")
        if target_w is not None and garment.slot in _TORSO_SLOTS:
            # Soft unary preference toward reasonable per-piece warmth
            ideal_piece = min(5.0, max(1.0, float(target_w) / 2.0))
            score -= abs(float(garment.warmth_weight) - ideal_piece) * 3.0

        if emb_cache.ctx_cos is not None:
            idx = emb_cache.index_by_id.get(garment.id)
            if idx is not None and not emb_cache.zero_mask[idx]:
                score += float(emb_cache.ctx_cos[idx]) * 25.0

        return score

    def _prepare_fast_rules(self) -> tuple[list[tuple[float, Any, bool]], float]:
        prepared: list[tuple[float, Any, bool]] = []
        w_sum = 0.0
        for rule in self.registry.scoring_rules:
            w = float(rule.default_weight)
            w_sum += w
            if rule.rule_id == "vibe":
                prepared.append((w, None, True))
            else:
                fast_fn = getattr(rule, "score_fast", None)
                if callable(fast_fn):
                    prepared.append((w, fast_fn, False))
                else:
                    prepared.append((w, lambda items, d, _r=rule: float(_r.evaluate(items, d).score), False))
        return prepared, w_sum

    def _fast_score(
        self,
        items_by_slot: dict[str, Any],
        directives: dict[str, Any],
        emb_cache: _PrecomputedEmbeddings,
        prepared_rules: list[tuple[float, Any, bool]] | None = None,
        w_sum: float = 0.0,
        valid_idx: list[int] | None = None,
    ) -> float:
        if prepared_rules is None:
            prepared_rules, w_sum = self._prepare_fast_rules()
        if w_sum <= 0.0:
            return 0.0
        weighted = 0.0
        for w, fn, is_vibe in prepared_rules:
            if is_vibe:
                s = (
                    emb_cache.vibe_fast_indices(valid_idx)
                    if valid_idx is not None
                    else emb_cache.vibe_fast([g.id for g in items_by_slot.values()])
                )
            else:
                try:
                    s = float(fn(items_by_slot, directives))
                except TypeError:
                    s = 0.0
            weighted += w * s
        return weighted / w_sum

    def _evaluate_full(
        self,
        items_by_slot: dict[str, Any],
        directives: dict[str, Any],
    ) -> tuple[float, dict[str, dict[str, Any]]]:
        rules = self.registry.scoring_rules
        if not rules:
            return 0.0, {}
        breakdown: dict[str, dict[str, Any]] = {}
        w_sum = 0.0
        weighted = 0.0
        for rule in rules:
            rs = rule.evaluate(items_by_slot, directives)
            entry = _rule_score_to_dict(rs, rule)
            breakdown[entry["rule_id"]] = entry
            w = entry["weight"]
            w_sum += w
            weighted += w * entry["score"]
        total = round(weighted / w_sum, 2) if w_sum > 0 else 0.0
        return total, breakdown

    def _select_templates(
        self,
        anchored: dict[str, Any],
        pools: dict[str, list[Any]],
        required_slots: set[str],
        optional_slots: set[str],
        forbidden_slots: set[str],
    ) -> list[tuple[str, list[str], list[EmptySlotGap]]]:
        templates: list[tuple[str, list[str], list[EmptySlotGap], int]] = []

        def _has_slot(slot: str) -> bool:
            return slot in anchored or len(pools.get(slot, ())) > 0

        candidates = []
        if "one_piece" not in anchored:
            candidates.append(("separates", ("base_top", "bottom", "footwear"), _SEPARATES_ORDER))
        if "base_top" not in anchored and "bottom" not in anchored:
            candidates.append(("one_piece", ("one_piece", "footwear"), _ONE_PIECE_ORDER))

        for name, core_req, order in candidates:
            excluded = {"one_piece"} if name == "separates" else {"base_top", "bottom"}
            req_set = set(core_req) | (required_slots - excluded)
            gaps: list[EmptySlotGap] = []
            core_gaps = 0
            for slot in order:
                if slot in req_set and not _has_slot(slot):
                    gaps.append(
                        EmptySlotGap(
                            slot=slot,
                            reason=f"No eligible {slot} matches active conditions",
                        )
                    )
                    if slot in core_req:
                        core_gaps += 1

            active_slots: list[str] = []
            for slot in order:
                if slot in anchored:
                    active_slots.append(slot)
                elif slot in forbidden_slots:
                    continue
                elif (slot in req_set or slot in optional_slots) and _has_slot(slot):
                    active_slots.append(slot)
                elif slot in ("base_top", "bottom", "one_piece", "footwear") and _has_slot(slot):
                    active_slots.append(slot)

            # Only consider one_piece template if one_piece exists or no separates core exists
            if name == "one_piece" and not _has_slot("one_piece"):
                if "separates" in [c[0] for c in candidates] and (
                    _has_slot("base_top") or _has_slot("bottom")
                ):
                    continue
            if name == "separates" and not _has_slot("base_top") and not _has_slot("bottom"):
                if "one_piece" in [c[0] for c in candidates] and _has_slot("one_piece"):
                    continue

            if active_slots:
                templates.append((name, active_slots, gaps, core_gaps))

        if not templates:
            return []

        zero_gap = [t for t in templates if not t[2]]
        if zero_gap:
            return [(t[0], t[1], t[2]) for t in zero_gap]

        # All templates have gaps: pick fewest core gaps, then fewest total gaps
        templates.sort(key=lambda t: (t[3], len(t[2]), 0 if t[0] == "separates" else 1))
        best = templates[0]
        return [(best[0], best[1], best[2])]

    def _beam_search(
        self,
        active_slots: list[str],
        anchored: dict[str, Any],
        pruned_pools: dict[str, list[Any]],
        directives: dict[str, Any],
        emb_cache: _PrecomputedEmbeddings,
    ) -> list[tuple[float, dict[str, Any]]]:
        prepared_rules, w_sum = self._prepare_fast_rules()
        idx_map = emb_cache.index_by_id
        zm = emb_cache.zero_mask_list
        beam: list[tuple[float, dict[str, Any], list[int]]] = [(0.0, {}, [])]
        for slot in active_slots:
            cands = [anchored[slot]] if slot in anchored else pruned_pools.get(slot, [])
            if not cands:
                continue
            cand_meta = [(g, -1 if zm[idx_map[g.id]] else idx_map[g.id]) for g in cands]
            next_beam: list[tuple[float, dict[str, Any], list[int]]] = []
            for _score, state, v_idxs in beam:
                mid = state.get("mid_layer") if slot == "outerwear" else None
                outer = state.get("outerwear") if slot == "mid_layer" else None
                both_locked = "outerwear" in anchored and "mid_layer" in anchored
                for g, g_idx in cand_meta:
                    if mid is not None and not _layering_allowed(g, mid, both_locked=both_locked):
                        continue
                    if outer is not None and not _layering_allowed(outer, g, both_locked=both_locked):
                        continue
                    new_state = state.copy()
                    new_state[slot] = g
                    new_idxs = v_idxs + [g_idx] if g_idx >= 0 else v_idxs
                    s = self._fast_score(
                        new_state, directives, emb_cache, prepared_rules, w_sum, new_idxs
                    )
                    next_beam.append((s, new_state, new_idxs))
            if not next_beam:
                continue
            next_beam.sort(key=lambda x: x[0], reverse=True)
            beam = next_beam[:BEAM_WIDTH]
        return [(s, st) for s, st, _idxs in beam]

    def _mmr_select(self, candidates: list[SolvedOutfit], limit: int) -> list[SolvedOutfit]:
        remaining = list(candidates)
        selected: list[SolvedOutfit] = []
        selected_cores: list[set[Any]] = []

        while remaining and len(selected) < limit:
            best_idx = 0
            best_adj = -1e9
            for idx, cand in enumerate(remaining):
                core_c = {cand.items_by_slot[s].id for s in CORE_SLOTS if s in cand.items_by_slot}
                max_overlap = 0.0
                for core_s in selected_cores:
                    denom = max(1, max(len(core_c), len(core_s)))
                    overlap = len(core_c & core_s) / denom
                    if overlap > max_overlap:
                        max_overlap = overlap
                penalty = MMR_PENALTY_FACTOR * max_overlap if max_overlap > MMR_OVERLAP_THRESHOLD else 0.0
                adj = cand.total_score - penalty
                if adj > best_adj:
                    best_adj = adj
                    best_idx = idx
            chosen = remaining.pop(best_idx)
            selected.append(chosen)
            selected_cores.append(
                {chosen.items_by_slot[s].id for s in CORE_SLOTS if s in chosen.items_by_slot}
            )
        return selected

    async def solve(
        self,
        garments: list[Any],
        anchor_garments: list[Any] | None = None,
        conditions: dict[str, Any] | None = None,
        user_context: dict[str, Any] | None = None,
        limit: int = 10,
    ) -> SolverResult:
        anchors = anchor_garments or []
        anchored = _validate_anchors(anchors)
        raw_conditions = conditions or {}
        u_ctx = user_context or {}

        resolved_all, policy, directives = await self._resolve_conditions(raw_conditions, u_ctx)
        required_slots, optional_slots, forbidden_slots, _t, _tol = _slot_policy_copy(policy)

        pools = self._filter_garments(garments, resolved_all)

        # Build embedding cache across all pool items + locked anchors
        seen_ids: set[Any] = set()
        unique_items: list[Any] = []
        for g in anchors:
            if g.id not in seen_ids:
                seen_ids.add(g.id)
                unique_items.append(g)
        for slot_items in pools.values():
            for g in slot_items:
                if g.id not in seen_ids:
                    seen_ids.add(g.id)
                    unique_items.append(g)

        ctx_vec = _normalize_vec(directives.get("mood_clip_vector"))
        if ctx_vec is None:
            ctx_vec = _normalize_vec(directives.get("context_clip_vector"))
        emb_cache = _PrecomputedEmbeddings(unique_items, ctx_vec)

        pruned_pools: dict[str, list[Any]] = {}
        for slot, slot_items in pools.items():
            if slot in anchored:
                pruned_pools[slot] = [anchored[slot]]
            elif len(slot_items) <= TOP_K_PER_SLOT:
                pruned_pools[slot] = slot_items
            else:
                scored_items = sorted(
                    slot_items,
                    key=lambda g: self._unary_score(g, directives, emb_cache),
                    reverse=True,
                )
                pruned_pools[slot] = scored_items[:TOP_K_PER_SLOT]

        templates = self._select_templates(
            anchored, pools, required_slots, optional_slots, forbidden_slots
        )
        if not templates:
            return SolverResult(
                outfits=[],
                closet_gaps=[
                    EmptySlotGap(slot="closet", reason="No eligible garments match active conditions")
                ],
                resolved_conditions=resolved_all,
                resolved_weather=resolved_all.get("weather"),
            )

        all_scored: list[SolvedOutfit] = []
        seen_signatures: set[frozenset[Any]] = set()
        collected_gaps: list[EmptySlotGap] = []
        seen_gap_slots: set[str] = set()

        for template_name, active_slots, gaps in templates:
            for gap in gaps:
                if gap.slot not in seen_gap_slots:
                    seen_gap_slots.add(gap.slot)
                    collected_gaps.append(gap)

            beam = self._beam_search(active_slots, anchored, pruned_pools, directives, emb_cache)
            is_complete = len(gaps) == 0
            for _fast_s, items_by_slot in beam:
                if not items_by_slot:
                    continue
                sig = frozenset(g.id for g in items_by_slot.values())
                if sig in seen_signatures:
                    continue
                seen_signatures.add(sig)
                total_score, breakdown = self._evaluate_full(items_by_slot, directives)
                all_scored.append(
                    SolvedOutfit(
                        items_by_slot=items_by_slot,
                        total_score=total_score,
                        score_breakdown=breakdown,
                        is_complete=is_complete,
                        template=template_name,
                    )
                )

        all_scored.sort(key=lambda o: o.total_score, reverse=True)
        selected = self._mmr_select(all_scored, limit)
        return SolverResult(
            outfits=selected,
            closet_gaps=collected_gaps,
            resolved_conditions=resolved_all,
            resolved_weather=resolved_all.get("weather"),
        )

    async def reroll_slot(
        self,
        garments: list[Any],
        current_items_by_slot: dict[str, Any],
        target_slot: str,
        conditions: dict[str, Any] | None = None,
        user_context: dict[str, Any] | None = None,
        limit: int = 5,
    ) -> list[SolvedOutfit]:
        if target_slot in ("one_piece",) and (
            "base_top" in current_items_by_slot or "bottom" in current_items_by_slot
        ):
            raise SolverValidationError("Cannot reroll one_piece alongside base_top or bottom")
        if target_slot in ("base_top", "bottom") and "one_piece" in current_items_by_slot:
            raise SolverValidationError("Cannot reroll base_top or bottom alongside one_piece")

        resolved_all, _policy, directives = await self._resolve_conditions(
            conditions or {}, user_context or {}
        )
        pools = self._filter_garments(garments, resolved_all)
        current_in_slot = current_items_by_slot.get(target_slot)
        current_id = current_in_slot.id if current_in_slot is not None else None
        other_ids = {g.id for s, g in current_items_by_slot.items() if s != target_slot}

        template = "one_piece" if "one_piece" in current_items_by_slot else "separates"
        alternatives: list[SolvedOutfit] = []
        for g in pools.get(target_slot, []):
            if g.id == current_id or g.id in other_ids:
                continue
            if target_slot == "outerwear" and "mid_layer" in current_items_by_slot:
                if not _layering_allowed(g, current_items_by_slot["mid_layer"]):
                    continue
            if target_slot == "mid_layer" and "outerwear" in current_items_by_slot:
                if not _layering_allowed(current_items_by_slot["outerwear"], g):
                    continue
            candidate_items = dict(current_items_by_slot)
            candidate_items[target_slot] = g
            total_score, breakdown = self._evaluate_full(candidate_items, directives)
            alternatives.append(
                SolvedOutfit(
                    items_by_slot=candidate_items,
                    total_score=total_score,
                    score_breakdown=breakdown,
                    is_complete=True,
                    template=template,
                )
            )

        alternatives.sort(key=lambda o: o.total_score, reverse=True)
        return alternatives[:limit]
