import contextlib
import io
import json
import os
import tempfile
import unittest
from vlm_dynamic_tiling_planner import (
    ImageSpec,
    TilingError,
    VlmTilingConfig,
    VlmTilingPlanner,
)
from vlm_dynamic_tiling_planner.cli import main


class TestVlmDynamicTilingPlanner(unittest.TestCase):
    def test_wide_and_tall_images_pick_matching_aspect_grids(self):
        planner = VlmTilingPlanner(VlmTilingConfig(tile_size=448, max_tiles=9))
        wide = planner.plan_image(ImageSpec("wide", width=1792, height=448))
        tall = planner.plan_image(ImageSpec("tall", width=448, height=1344))
        self.assertGreater(wide.grid_cols, wide.grid_rows)
        self.assertGreater(tall.grid_rows, tall.grid_cols)
        self.assertAlmostEqual(wide.aspect_distortion, 1.0, places=3)
        self.assertAlmostEqual(wide.padding_waste_ratio, 0.0, places=3)

    def test_crops_cover_entire_image_and_include_thumbnail_when_multi_tile(self):
        planner = VlmTilingPlanner(VlmTilingConfig(tile_size=448, max_tiles=6, include_thumbnail=True))
        plan = planner.plan_image(ImageSpec("doc", width=1344, height=896))
        self.assertTrue(plan.has_thumbnail)
        self.assertEqual(len(plan.crops), plan.num_tiles + 1)
        self.assertTrue(plan.crops[-1].is_thumbnail)
        self.assertEqual((plan.crops[-1].x1, plan.crops[-1].y1), (1344, 896))

    def test_single_tile_image_skips_redundant_thumbnail(self):
        planner = VlmTilingPlanner(VlmTilingConfig(tile_size=448, max_tiles=6, include_thumbnail=True))
        plan = planner.plan_image(ImageSpec("icon", width=400, height=400))
        self.assertEqual(plan.num_tiles, 1)
        self.assertFalse(plan.has_thumbnail)
        self.assertEqual(plan.visual_tokens, 256)

    def test_batch_budget_scales_down_tiles_without_exceeding_limit(self):
        planner = VlmTilingPlanner(VlmTilingConfig(tile_size=448, max_tiles=9, include_thumbnail=True))
        imgs = [
            ImageSpec("a", width=1800, height=900),
            ImageSpec("b", width=900, height=1800),
            ImageSpec("c", width=1200, height=1200),
        ]
        batch = planner.plan_batch(imgs, total_token_budget=1536)
        self.assertLessEqual(batch.total_visual_tokens, 1536)
        self.assertEqual(len(batch.plans), 3)

    def test_validation_errors(self):
        with self.assertRaises(TilingError):
            VlmTilingConfig(tile_size=450, patch_size=14, pixel_shuffle_factor=2)
        with self.assertRaises(TilingError):
            ImageSpec("bad", width=0, height=100)
        planner = VlmTilingPlanner(VlmTilingConfig(tile_size=448, min_tiles=1))
        with self.assertRaises(TilingError):
            planner.plan_batch([ImageSpec("x", 500, 500)], total_token_budget=100)

    def test_cli_demo_and_file_mode(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(main([]), 0)
        out = json.loads(buf.getvalue())
        self.assertLessEqual(out["totalVisualTokens"], out["tokenBudget"])
        self.assertEqual(len(out["plans"]), 3)

        payload = {
            "token_budget": 1024,
            "images": [{"image_id": "chart", "width": 896, "height": 448}],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
            json.dump(payload, fh)
            path = fh.name
        try:
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                self.assertEqual(main(["--input", path]), 0)
            self.assertEqual(json.loads(buf2.getvalue())["plans"][0]["imageId"], "chart")
        finally:
            os.remove(path)
