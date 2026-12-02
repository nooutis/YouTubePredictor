"""Unit and integration tests for open-vocabulary object features and analysis."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image
import torch

from src.cv.config import CVConfig
from src.cv.dataset import DEFAULT_TABULAR_COLS, ThumbnailDataset
from src.cv.model import ThumbnailRegressor
from src.cv.object_analysis import analyze_object_features
from src.cv.object_features import (
    DEFAULT_OBJECT_FEATURE_COLS,
    OBJECT_GROUPS,
    Detection,
    OpenVocabDetector,
    compute_iou,
    exact_union_area_ratio,
    extract_object_features_dataset,
    extract_object_features_single,
    per_group_nms,
    resolve_prompt_groups,
    summarize_detections,
)
from src.cv.train import _resolve_object_features_csv

REPO_ROOT = Path(__file__).resolve().parents[1]


class _DeterministicFakeDetector(OpenVocabDetector):
    """Fake batched detector recording how many images were evaluated."""

    def __init__(self) -> None:
        self.calls: list[int] = []

    def detect_batch(self, images: list[Image.Image]) -> list[list[Detection]]:
        self.calls.append(len(images))
        outputs: list[list[Detection]] = []
        for idx, img in enumerate(images):
            w, h = img.size
            dets = [
                Detection(
                    group="person",
                    label="person",
                    conf=0.90,
                    bbox=(0.0, 0.0, w * 0.5, h * 0.5),
                )
            ]
            if idx % 2 == 0:
                dets.append(
                    Detection(
                        group="visual_cue",
                        label="arrow",
                        conf=0.80,
                        bbox=(w * 0.5, h * 0.5, float(w), float(h)),
                    )
                )
            outputs.append(dets)
        return outputs


class ObjectFeaturesTests(unittest.TestCase):
    def test_exact_union_area_ratio(self) -> None:
        self.assertEqual(exact_union_area_ratio([], 100, 100), 0.0)
        self.assertAlmostEqual(
            exact_union_area_ratio([(0, 0, 50, 50)], 100, 100), 0.25, places=6
        )
        # Disjoint 25% + 25% = 50%.
        self.assertAlmostEqual(
            exact_union_area_ratio([(0, 0, 50, 50), (50, 50, 100, 100)], 100, 100),
            0.50,
            places=6,
        )
        # Fully overlapping identical boxes stay 25%.
        self.assertAlmostEqual(
            exact_union_area_ratio([(0, 0, 50, 50), (0, 0, 50, 50)], 100, 100),
            0.25,
            places=6,
        )
        # Partial overlap: [0,0,60,50] (3000) + [40,0,100,50] (3000) - [40,0,60,50] (1000) = 5000/10000.
        self.assertAlmostEqual(
            exact_union_area_ratio([(0, 0, 60, 50), (40, 0, 100, 50)], 100, 100),
            0.50,
            places=6,
        )
        # Clamping out-of-bounds box returns <= 1.0.
        self.assertAlmostEqual(
            exact_union_area_ratio([(-50, -50, 200, 200)], 100, 100),
            1.0,
            places=6,
        )

    def test_per_group_nms(self) -> None:
        # Synonym duplicates within same group collapse to highest confidence.
        d1 = Detection(group="money", label="money", conf=0.65, bbox=(10, 10, 60, 60))
        d2 = Detection(group="money", label="cash", conf=0.88, bbox=(12, 12, 62, 62))
        # Identical bbox in a different group must be preserved.
        d3 = Detection(group="logo", label="logo", conf=0.72, bbox=(12, 12, 62, 62))

        self.assertGreater(compute_iou(d1.bbox, d2.bbox), 0.8)
        kept = per_group_nms([d1, d2, d3], iou_threshold=0.5)
        self.assertEqual(len(kept), 2)
        self.assertEqual([(d.group, d.label, d.conf) for d in kept], [
            ("money", "cash", 0.88),
            ("logo", "logo", 0.72),
        ])

    def test_resolve_prompt_groups(self) -> None:
        self.assertEqual(resolve_prompt_groups("person"), ["person"])
        self.assertEqual(resolve_prompt_groups("sports ball"), ["sports"])
        self.assertEqual(resolve_prompt_groups("game controller."), ["creator_gear"])
        self.assertEqual(resolve_prompt_groups("car."), ["vehicle"])
        # Whole-word check: "cartoon" must NOT match "car".
        self.assertEqual(resolve_prompt_groups("cartoon"), [])
        # Compound GroundingDINO label resolves both distinct groups.
        self.assertEqual(
            resolve_prompt_groups("person smartphone"),
            ["screen", "person"],
        )

    def test_summarize_detections_schema_and_empty(self) -> None:
        empty = summarize_detections([], width=320, height=180)
        self.assertEqual(tuple(empty.keys()), DEFAULT_OBJECT_FEATURE_COLS)
        self.assertEqual(len(empty), 44)
        self.assertTrue(all(v == 0.0 for v in empty.values()))

        dets = [
            Detection(group="person", label="person", conf=0.90, bbox=(0, 0, 160, 180)),
            Detection(group="money", label="money", conf=0.70, bbox=(160, 0, 320, 90)),
            Detection(group="money", label="cash", conf=0.50, bbox=(160, 0, 320, 90)),
        ]
        feats = summarize_detections(dets, width=320, height=180, nms_iou=0.5)
        self.assertEqual(tuple(feats.keys()), DEFAULT_OBJECT_FEATURE_COLS)
        self.assertEqual(feats["obj_total_count"], 2.0)
        self.assertEqual(feats["obj_unique_groups"], 2.0)
        self.assertAlmostEqual(feats["obj_total_area"], 0.75, places=6)
        self.assertAlmostEqual(feats["obj_max_area"], 0.50, places=6)
        self.assertAlmostEqual(feats["obj_mean_conf"], 0.80, places=6)
        self.assertAlmostEqual(feats["obj_main_cx"], 0.25, places=6)
        self.assertAlmostEqual(feats["obj_main_cy"], 0.50, places=6)
        self.assertAlmostEqual(feats["obj_entropy"], math.log(2.0), places=6)
        self.assertEqual(feats["obj_person_count"], 1.0)
        self.assertEqual(feats["obj_money_count"], 1.0)
        self.assertEqual(feats["obj_money_max_conf"], 0.70)
        self.assertAlmostEqual(feats["obj_money_area"], 0.25, places=6)

    def test_resumable_dataset_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            images_dir = tmp_dir / "thumbs"
            images_dir.mkdir()

            vids = [f"vid_{i:02d}" for i in range(9)]
            # Create 8 valid JPEGs; leave vid_08 missing to test obj_read_ok=0.
            for vid in vids[:8]:
                Image.new("RGB", (320, 180), color=(30, 80, 140)).save(images_dir / f"{vid}.jpg")

            splits_csv = tmp_dir / "split.csv"
            pd.DataFrame(
                {
                    "video_id": vids,
                    "channel_title": [f"ch_{i % 3}" for i in range(9)],
                    "category": ["Gaming"] * 9,
                    "y": np.linspace(-5.0, -3.0, 9),
                    "y_top": [0, 0, 0, 0, 1, 1, 1, 1, 0],
                    "split": ["train"] * 9,
                }
            ).to_csv(splits_csv, index=False)

            out_csv = tmp_dir / "object_features.csv"
            fake_det = _DeterministicFakeDetector()

            extract_object_features_dataset(
                splits_csv=splits_csv,
                images_dir=images_dir,
                output_csv=out_csv,
                batch_size=2,
                limit=4,
                checkpoint_every=2,
                detector=fake_det,
            )
            df_part = pd.read_csv(out_csv)
            self.assertEqual(len(df_part), 4)
            self.assertEqual(sum(fake_det.calls), 4)

            # Resume without limit: only the remaining 4 valid + 1 missing image are processed.
            fake_det.calls.clear()
            extract_object_features_dataset(
                splits_csv=splits_csv,
                images_dir=images_dir,
                output_csv=out_csv,
                batch_size=3,
                checkpoint_every=2,
                detector=fake_det,
            )
            df_full = pd.read_csv(out_csv)
            self.assertEqual(len(df_full), 9)
            self.assertEqual(df_full["video_id"].nunique(), 9)
            self.assertEqual(sum(fake_det.calls), 4)
            self.assertEqual(int(df_full.loc[df_full["video_id"] == "vid_08", "obj_read_ok"].iloc[0]), 0)
            self.assertEqual(int((df_full["obj_read_ok"] == 1).sum()), 8)

            # Also test single-image extraction helper.
            single = extract_object_features_single(images_dir / "vid_00.jpg", detector=fake_det)
            self.assertEqual(tuple(single.keys()), DEFAULT_OBJECT_FEATURE_COLS)
            self.assertGreater(single["obj_total_count"], 0.0)

    def test_analyze_object_features_on_real_split(self) -> None:
        real_splits = REPO_ROOT / "data" / "split.csv"
        real_features = REPO_ROOT / "data" / "features.csv"
        self.assertTrue(real_splits.is_file())
        self.assertTrue(real_features.is_file())

        splits_df = pd.read_csv(real_splits)
        self.assertEqual(len(splits_df), 24477)

        rng = np.random.default_rng(42)
        # Assign visual_cue on alternating videos in multi-video channels and randomly
        # on single-video channels (so ch_size is not a confounder), with a +0.50 lift on y.
        ch_order = splits_df.groupby("channel_title").cumcount()
        ch_size = splits_df.groupby("channel_title")["video_id"].transform("size")
        single_mask = ch_size == 1
        random_single = pd.Series(rng.binomial(1, 0.45, size=len(splits_df)), index=splits_df.index)
        cue_present = np.where(single_mask, random_single, (ch_order % 2 == 1).astype(int))
        cue_present = pd.Series(cue_present, index=splits_df.index)

        lifted_splits = splits_df.copy()
        lifted_splits["y"] = lifted_splits["y"] + 0.50 * cue_present

        obj_data: dict[str, np.ndarray | list[str]] = {
            "video_id": lifted_splits["video_id"].astype(str).tolist(),
            "obj_read_ok": np.ones(len(lifted_splits), dtype=int),
        }
        for col in DEFAULT_OBJECT_FEATURE_COLS:
            obj_data[col] = np.zeros(len(lifted_splits), dtype=np.float32)

        person_present = rng.binomial(1, 0.45, size=len(lifted_splits))
        obj_data["obj_person_count"] = person_present.astype(np.float32)
        obj_data["obj_person_area"] = (person_present * rng.uniform(0.05, 0.35, size=len(lifted_splits))).astype(np.float32)
        obj_data["obj_person_max_conf"] = (person_present * 0.85).astype(np.float32)

        obj_data["obj_visual_cue_count"] = cue_present.to_numpy(dtype=np.float32)
        obj_data["obj_visual_cue_area"] = (cue_present.to_numpy(dtype=np.float32) * 0.12).astype(np.float32)
        obj_data["obj_visual_cue_max_conf"] = (cue_present.to_numpy(dtype=np.float32) * 0.82).astype(np.float32)

        obj_data["obj_total_count"] = obj_data["obj_person_count"] + obj_data["obj_visual_cue_count"]
        obj_data["obj_unique_groups"] = ((person_present > 0).astype(int) + cue_present.to_numpy()).astype(np.float32)
        obj_data["obj_total_area"] = np.clip(obj_data["obj_person_area"] + obj_data["obj_visual_cue_area"], 0.0, 1.0)
        obj_data["obj_max_area"] = np.maximum(obj_data["obj_person_area"], obj_data["obj_visual_cue_area"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tmp_splits = tmp_dir / "split.csv"
            tmp_obj = tmp_dir / "object_features.csv"
            out_dir = tmp_dir / "analysis"
            lifted_splits.to_csv(tmp_splits, index=False)
            pd.DataFrame(obj_data).to_csv(tmp_obj, index=False)

            results = analyze_object_features(
                splits_csv=tmp_splits,
                object_features_csv=tmp_obj,
                features_csv=real_features,
                output_dir=out_dir,
            )

            gs = results["group_summary"]
            fc = results["feature_correlations"]
            cb = results["category_breakdown"]
            self.assertEqual(len(gs), len(OBJECT_GROUPS))
            self.assertEqual(len(fc), len(DEFAULT_OBJECT_FEATURE_COLS))
            self.assertGreater(len(cb), 0)

            cue_row = gs.loc[gs["group"] == "visual_cue"].iloc[0]
            self.assertGreater(cue_row["delta_y_within_channel"], 0.40)
            self.assertLess(cue_row["delta_y_within_channel"], 0.60)
            self.assertGreater(cue_row["area_partial_r"], 0.08)

            cue_corr = fc.loc[fc["feature"] == "obj_visual_cue_area"].iloc[0]
            self.assertGreater(cue_corr["partial_r_y"], 0.08)

            self.assertTrue((out_dir / "object_group_summary.csv").is_file())
            self.assertTrue((out_dir / "object_feature_correlations.csv").is_file())
            self.assertTrue((out_dir / "object_category_breakdown.csv").is_file())

    def test_cv_pipeline_integration(self) -> None:
        cfg_base = CVConfig.from_experiment("finetuning_siglip_384")
        cfg_obj = CVConfig.from_experiment("finetuning_siglip_384_objects")
        cfg_conv_obj = CVConfig.from_experiment("convnext_tiny_objects")
        self.assertFalse(cfg_base.use_object_features)
        self.assertTrue(cfg_obj.use_object_features)
        self.assertTrue(cfg_conv_obj.use_object_features)

        real_splits = pd.read_csv(REPO_ROOT / "data" / "split.csv").head(12).copy()
        real_features = REPO_ROOT / "data" / "features.csv"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            images_dir = tmp_dir / "thumbs"
            images_dir.mkdir()
            for vid in real_splits["video_id"].astype(str):
                Image.new("RGB", (64, 64), color=(120, 60, 40)).save(images_dir / f"{vid}.jpg")

            real_splits["split"] = ["train"] * 8 + ["val"] * 4
            splits_csv = tmp_dir / "split.csv"
            real_splits.to_csv(splits_csv, index=False)

            obj_csv = tmp_dir / "object_features.csv"
            obj_df = pd.DataFrame(
                {
                    "video_id": real_splits["video_id"].astype(str).tolist(),
                    "obj_read_ok": np.ones(len(real_splits), dtype=int),
                    **{col: np.linspace(0.0, 1.0, len(real_splits)) for col in DEFAULT_OBJECT_FEATURE_COLS},
                }
            )
            obj_df.to_csv(obj_csv, index=False)

            cfg_disabled = CVConfig(
                splits_csv=splits_csv,
                object_features_csv=obj_csv,
                images_dir=images_dir,
                use_object_features=False,
            )
            cfg_enabled = CVConfig(
                splits_csv=splits_csv,
                object_features_csv=obj_csv,
                images_dir=images_dir,
                use_object_features=True,
            )
            self.assertIsNone(_resolve_object_features_csv(cfg_disabled))
            self.assertEqual(_resolve_object_features_csv(cfg_enabled), obj_csv)

            train_ds = ThumbnailDataset(
                splits_csv=splits_csv,
                images_dir=images_dir,
                split="train",
                features_csv=real_features,
                object_features_csv=obj_csv,
            )
            val_ds = ThumbnailDataset(
                splits_csv=splits_csv,
                images_dir=images_dir,
                split="val",
                channel_vocab=train_ds.channel_vocab,
                category_vocab=train_ds.category_vocab,
                features_csv=real_features,
                object_features_csv=obj_csv,
                tabular_cols=train_ds.tabular_cols,
                tabular_stats=train_ds.tabular_stats,
            )

            expected_len = len(DEFAULT_TABULAR_COLS) + len(DEFAULT_OBJECT_FEATURE_COLS)
            self.assertEqual(len(train_ds.tabular_cols), expected_len)
            self.assertEqual(val_ds.tabular_cols, train_ds.tabular_cols)

            sample_img, _targets, _vid, ch_idx, cat_idx, tab_vec, _txt = train_ds[0]
            self.assertEqual(tab_vec.shape, (expected_len,))

            model = ThumbnailRegressor(
                model_name="resnet18",
                pretrained=False,
                use_metadata=True,
                use_channel_emb=False,
                num_channels=len(train_ds.channel_vocab),
                num_categories=len(train_ds.category_vocab),
                num_tabular_features=len(train_ds.tabular_cols),
                text_emb_dim=0,
            )
            model.eval()
            with torch.no_grad():
                out = model(
                    sample_img.unsqueeze(0),
                    channel_idx=torch.tensor([ch_idx], dtype=torch.long),
                    category_idx=torch.tensor([cat_idx], dtype=torch.long),
                    tabular=tab_vec.unsqueeze(0),
                )
            self.assertEqual(tuple(out.shape), (1, 2))
            self.assertTrue(torch.isfinite(out).all().item())

    def test_notebook_valid_json_and_python_syntax(self) -> None:
        nb_paths = [
            REPO_ROOT / "notebooks" / "cv" / "03_cv_experiments.ipynb",
            REPO_ROOT / "notebooks" / "cv" / "04_object_features_analysis.ipynb",
        ]
        loaded: dict[str, dict] = {}
        for nb_path in nb_paths:
            self.assertTrue(nb_path.is_file(), f"Missing notebook: {nb_path}")
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb.get("nbformat"), 4)
            self.assertIn("cells", nb)
            code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
            self.assertGreaterEqual(len(code_cells), 4)
            for cell in code_cells:
                lines = [
                    line
                    for line in "".join(cell["source"]).splitlines()
                    if not line.lstrip().startswith(("!", "%"))
                ]
                ast.parse("\n".join(lines))
            loaded[nb_path.name] = nb

        nb3_text = "\n".join(
            "".join(c.get("source", [])) for c in loaded["03_cv_experiments.ipynb"]["cells"]
        )
        self.assertIn("OBJECT_FEATURES_CSV", nb3_text)
        self.assertIn("analyze_object_features", nb3_text)
        self.assertIn("DEFAULT_OBJECT_FEATURE_COLS", nb3_text)

        nb4_cells = loaded["04_object_features_analysis.ipynb"]["cells"]
        for idx, cell in enumerate(nb4_cells):
            if cell.get("cell_type") == "code":
                self.assertGreater(idx, 0)
                self.assertEqual(
                    nb4_cells[idx - 1].get("cell_type"),
                    "markdown",
                    f"Code cell {idx} in 04_object_features_analysis.ipynb must follow a markdown cell.",
                )


if __name__ == "__main__":
    unittest.main()
