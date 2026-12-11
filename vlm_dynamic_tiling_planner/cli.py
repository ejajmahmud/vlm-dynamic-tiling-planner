"""CLI for VLM Dynamic Tiling Planner."""
import argparse
import json
from typing import List, Optional
from .core import ImageSpec, VlmTilingConfig, VlmTilingPlanner


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Plan dynamic VLM image tile grids and visual token budgets")
    parser.add_argument("--input", help="JSON file with config, token_budget, and images")
    parser.add_argument("--tile-size", type=int, default=448, help="Tile pixel side length")
    parser.add_argument("--max-tiles", type=int, default=9, help="Maximum tiles per image")
    parser.add_argument("--token-budget", type=int, default=3072, help="Batch visual token budget")
    args = parser.parse_args(argv)

    if args.input:
        with open(args.input, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        cfg_raw = payload.get("config", {})
        config = VlmTilingConfig(
            tile_size=int(cfg_raw.get("tile_size", args.tile_size)),
            patch_size=int(cfg_raw.get("patch_size", 14)),
            pixel_shuffle_factor=int(cfg_raw.get("pixel_shuffle_factor", 2)),
            max_tiles=int(cfg_raw.get("max_tiles", args.max_tiles)),
            include_thumbnail=bool(cfg_raw.get("include_thumbnail", True)),
        )
        images = [ImageSpec(**img) for img in payload["images"]]
        budget = int(payload.get("token_budget", args.token_budget))
    else:
        config = VlmTilingConfig(tile_size=args.tile_size, max_tiles=args.max_tiles)
        images = [
            ImageSpec("wide-banner", width=1800, height=450),
            ImageSpec("tall-receipt", width=500, height=1600),
            ImageSpec("square-chart", width=896, height=896),
        ]
        budget = args.token_budget

    batch = VlmTilingPlanner(config).plan_batch(images, total_token_budget=budget)
    print(json.dumps({
        "tokenBudget": batch.token_budget,
        "totalVisualTokens": batch.total_visual_tokens,
        "budgetUtilizedRatio": batch.budget_utilized_ratio,
        "plans": [
            {
                "imageId": p.image_id,
                "grid": f"{p.grid_rows}x{p.grid_cols}",
                "numTiles": p.num_tiles,
                "hasThumbnail": p.has_thumbnail,
                "visualTokens": p.visual_tokens,
                "aspectDistortion": p.aspect_distortion,
                "paddingWasteRatio": p.padding_waste_ratio,
            }
            for p in batch.plans
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
