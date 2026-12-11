"""Aspect-ratio-preserving dynamic image tiling and patch token budgeting for VLMs."""
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


class TilingError(ValueError):
    """Raised on invalid image dimensions, tile configs, or insufficient token budgets."""


@dataclass(frozen=True)
class VlmTilingConfig:
    """Vision encoder tiling and patch tokenization geometry."""
    tile_size: int = 448
    patch_size: int = 14
    pixel_shuffle_factor: int = 2
    min_tiles: int = 1
    max_tiles: int = 12
    include_thumbnail: bool = True
    aspect_weight: float = 4.0
    waste_weight: float = 2.0
    upscale_weight: float = 1.5
    downscale_weight: float = 0.6

    def __post_init__(self) -> None:
        if self.tile_size <= 0 or self.patch_size <= 0 or self.pixel_shuffle_factor <= 0:
            raise TilingError("tile_size, patch_size, and pixel_shuffle_factor must be positive")
        if self.tile_size % (self.patch_size * self.pixel_shuffle_factor) != 0:
            raise TilingError("tile_size must be divisible by patch_size * pixel_shuffle_factor")
        if self.min_tiles <= 0 or self.max_tiles < self.min_tiles:
            raise TilingError("Invalid min_tiles/max_tiles bounds")

    @property
    def tokens_per_tile(self) -> int:
        side_tokens = self.tile_size // (self.patch_size * self.pixel_shuffle_factor)
        return side_tokens * side_tokens


@dataclass(frozen=True)
class ImageSpec:
    """Input image metadata for tiling planning."""
    image_id: str
    width: int
    height: int

    def __post_init__(self) -> None:
        if not self.image_id:
            raise TilingError("image_id must be non-empty")
        if self.width <= 0 or self.height <= 0:
            raise TilingError("Image width and height must be positive")


@dataclass(frozen=True)
class TileCropBox:
    """Crop rectangle in original image pixel coordinates for a single VLM tile."""
    tile_index: int
    row: int
    col: int
    x0: int
    y0: int
    x1: int
    y1: int
    is_thumbnail: bool = False


@dataclass(frozen=True)
class TilingPlan:
    """Optimal dynamic grid layout, padding waste, crop boxes, and token budget."""
    image_id: str
    orig_width: int
    orig_height: int
    grid_rows: int
    grid_cols: int
    num_tiles: int
    has_thumbnail: bool
    target_width: int
    target_height: int
    resized_width: int
    resized_height: int
    aspect_distortion: float
    padding_waste_ratio: float
    visual_tokens: int
    crops: Tuple[TileCropBox, ...]
    score: float


@dataclass(frozen=True)
class BatchTilingPlan:
    """Multi-image dynamic tiling allocation fitted inside a visual token budget."""
    token_budget: int
    total_visual_tokens: int
    budget_utilized_ratio: float
    plans: Tuple[TilingPlan, ...]


class VlmTilingPlanner:
    """Selects optimal dynamic tile grids and packs multi-image visual token budgets."""

    def __init__(self, config: Optional[VlmTilingConfig] = None) -> None:
        self.config = config or VlmTilingConfig()

    def candidate_grids(self, min_tiles: int, max_tiles: int) -> List[Tuple[int, int]]:
        grids: List[Tuple[int, int]] = []
        for total in range(min_tiles, max_tiles + 1):
            for rows in range(1, total + 1):
                if total % rows == 0:
                    cols = total // rows
                    grids.append((rows, cols))
        return grids

    def _evaluate_grid(self, image: ImageSpec, rows: int, cols: int) -> TilingPlan:
        cfg = self.config
        target_w = cols * cfg.tile_size
        target_h = rows * cfg.tile_size

        orig_ar = image.width / image.height
        grid_ar = target_w / target_h
        aspect_distortion = max(orig_ar / grid_ar, grid_ar / orig_ar)

        # Aspect-preserving letterbox fit inside (target_w, target_h)
        scale = min(target_w / image.width, target_h / image.height)
        resized_w = max(1, min(target_w, int(round(image.width * scale))))
        resized_h = max(1, min(target_h, int(round(image.height * scale))))

        canvas_area = target_w * target_h
        content_area = resized_w * resized_h
        padding_waste = max(0.0, 1.0 - (content_area / canvas_area))

        upscale_pen = max(0.0, scale - 1.0)
        downscale_pen = max(0.0, (1.0 / scale) - 1.0) if scale < 1.0 else 0.0

        score = (
            cfg.aspect_weight * (aspect_distortion - 1.0)
            + cfg.waste_weight * padding_waste
            + cfg.upscale_weight * upscale_pen
            + cfg.downscale_weight * downscale_pen
        )

        # Compute source-space crop bounding boxes corresponding to each tile
        crops: List[TileCropBox] = []
        tile_idx = 0
        for r in range(rows):
            y0 = int(round((r * image.height) / rows))
            y1 = int(round(((r + 1) * image.height) / rows))
            for c in range(cols):
                x0 = int(round((c * image.width) / cols))
                x1 = int(round(((c + 1) * image.width) / cols))
                crops.append(TileCropBox(
                    tile_index=tile_idx,
                    row=r,
                    col=c,
                    x0=x0,
                    y0=y0,
                    x1=max(x0 + 1, x1),
                    y1=max(y0 + 1, y1),
                    is_thumbnail=False,
                ))
                tile_idx += 1

        has_thumb = cfg.include_thumbnail and (rows * cols > 1)
        if has_thumb:
            crops.append(TileCropBox(
                tile_index=tile_idx,
                row=-1,
                col=-1,
                x0=0,
                y0=0,
                x1=image.width,
                y1=image.height,
                is_thumbnail=True,
            ))

        total_tile_slots = rows * cols + (1 if has_thumb else 0)
        visual_tokens = total_tile_slots * cfg.tokens_per_tile

        return TilingPlan(
            image_id=image.image_id,
            orig_width=image.width,
            orig_height=image.height,
            grid_rows=rows,
            grid_cols=cols,
            num_tiles=rows * cols,
            has_thumbnail=has_thumb,
            target_width=target_w,
            target_height=target_h,
            resized_width=resized_w,
            resized_height=resized_h,
            aspect_distortion=round(aspect_distortion, 4),
            padding_waste_ratio=round(padding_waste, 4),
            visual_tokens=visual_tokens,
            crops=tuple(crops),
            score=round(score, 6),
        )

    def plan_image(self, image: ImageSpec, max_tiles_override: Optional[int] = None) -> TilingPlan:
        """Selects the optimal tile grid for a single image."""
        max_t = self.config.max_tiles if max_tiles_override is None else max_tiles_override
        if max_t < self.config.min_tiles:
            raise TilingError(f"max_tiles_override ({max_t}) < min_tiles ({self.config.min_tiles})")
        grids = self.candidate_grids(self.config.min_tiles, max_t)
        plans = [self._evaluate_grid(image, r, c) for r, c in grids]
        plans.sort(key=lambda p: (p.score, p.num_tiles, p.grid_rows, p.grid_cols))
        return plans[0]

    def plan_batch(self, images: Sequence[ImageSpec], total_token_budget: int) -> BatchTilingPlan:
        """Allocates per-image max_tiles so total visual tokens fit within `total_token_budget`."""
        if not images:
            raise TilingError("images cannot be empty")
        tpt = self.config.tokens_per_tile
        min_per_img = (self.config.min_tiles + (1 if self.config.include_thumbnail and self.config.min_tiles > 1 else 0)) * tpt
        if total_token_budget < len(images) * min_per_img:
            raise TilingError(
                f"total_token_budget ({total_token_budget}) too small for {len(images)} images "
                f"(minimum {len(images) * min_per_img} tokens)"
            )

        # Start with unconstrained best plans per image, then iteratively down-tile lowest-impact images
        max_caps: Dict[str, int] = {img.image_id: self.config.max_tiles for img in images}
        plans: Dict[str, TilingPlan] = {img.image_id: self.plan_image(img, max_caps[img.image_id]) for img in images}

        def total_tokens() -> int:
            return sum(p.visual_tokens for p in plans.values())

        while total_tokens() > total_token_budget:
            best_shrink: Optional[Tuple[float, str, TilingPlan]] = None
            for img in images:
                cur_plan = plans[img.image_id]
                if cur_plan.num_tiles <= self.config.min_tiles:
                    continue
                next_plan = self.plan_image(img, max_tiles_override=cur_plan.num_tiles - 1)
                tok_saved = cur_plan.visual_tokens - next_plan.visual_tokens
                if tok_saved <= 0:
                    continue
                score_loss = max(0.0, next_plan.score - cur_plan.score)
                cost_per_tok = score_loss / tok_saved
                if best_shrink is None or cost_per_tok < best_shrink[0]:
                    best_shrink = (cost_per_tok, img.image_id, next_plan)

            if best_shrink is None:
                break
            _, shrink_id, new_plan = best_shrink
            plans[shrink_id] = new_plan

        ordered = tuple(plans[img.image_id] for img in images)
        used_tokens = sum(p.visual_tokens for p in ordered)
        if used_tokens > total_token_budget:
            raise TilingError("Unable to satisfy total_token_budget within min_tiles constraints")

        return BatchTilingPlan(
            token_budget=total_token_budget,
            total_visual_tokens=used_tokens,
            budget_utilized_ratio=round(used_tokens / total_token_budget, 4),
            plans=ordered,
        )
