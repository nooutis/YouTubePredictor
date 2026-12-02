"""Open-vocabulary object detection (YOLO-World / GroundingDINO) for YouTube thumbnails.

Extracts interpretable semantic object counts, exact union areas, confidence scores,
and compositional layout features into `object_features.csv` (resumable, batched).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import argparse
from dataclasses import dataclass
import inspect
import math
from pathlib import Path
import re
from typing import Any, Optional

import numpy as np
import pandas as pd
from PIL import Image
import torch

from src.cv.config import default_device

IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")

OBJECT_VOCABULARY: dict[str, tuple[str, ...]] = {
    "person": ("person",),
    "screen": ("screen", "smartphone", "laptop", "television"),
    "vehicle": ("car", "motorcycle", "airplane"),
    "food": ("food", "drink"),
    "animal": ("dog", "cat", "bird", "wild animal"),
    "logo": ("logo", "flag"),
    "money": ("money", "cash"),
    "microphone": ("microphone",),
    "instrument": ("musical instrument", "guitar"),
    "sports": ("sports ball", "trophy"),
    "creator_gear": ("game controller", "headphones", "camera"),
    "visual_cue": ("arrow", "fire", "explosion"),
}

OBJECT_GROUPS: tuple[str, ...] = tuple(OBJECT_VOCABULARY.keys())

GLOBAL_OBJECT_FEATURE_COLS: tuple[str, ...] = (
    "obj_total_count",
    "obj_unique_groups",
    "obj_total_area",
    "obj_max_area",
    "obj_mean_conf",
    "obj_main_cx",
    "obj_main_cy",
    "obj_entropy",
)

GROUP_OBJECT_FEATURE_COLS: tuple[str, ...] = tuple(
    col
    for group in OBJECT_GROUPS
    for col in (
        f"obj_{group}_count",
        f"obj_{group}_area",
        f"obj_{group}_max_conf",
    )
)

DEFAULT_OBJECT_FEATURE_COLS: tuple[str, ...] = (
    *GLOBAL_OBJECT_FEATURE_COLS,
    *GROUP_OBJECT_FEATURE_COLS,
)

CSV_COLUMNS: tuple[str, ...] = ("video_id", "obj_read_ok", *DEFAULT_OBJECT_FEATURE_COLS)


@dataclass(frozen=True)
class Detection:
    """Single open-vocabulary detection in pixel `[x1, y1, x2, y2]` coordinates."""

    group: str
    label: str
    conf: float
    bbox: tuple[float, float, float, float]


def empty_object_features() -> dict[str, float]:
    """Return a zero-filled feature dictionary matching `DEFAULT_OBJECT_FEATURE_COLS`."""
    return {col: 0.0 for col in DEFAULT_OBJECT_FEATURE_COLS}


def _clamp_box(
    box: tuple[float, float, float, float],
    width: int,
    height: int,
) -> Optional[tuple[float, float, float, float]]:
    if width <= 0 or height <= 0:
        return None
    x1 = min(max(float(box[0]), 0.0), float(width))
    y1 = min(max(float(box[1]), 0.0), float(height))
    x2 = min(max(float(box[2]), 0.0), float(width))
    y2 = min(max(float(box[3]), 0.0), float(height))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute intersection-over-union between two `[x1, y1, x2, y2]` boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter_area
    return float(inter_area / denom) if denom > 0.0 else 0.0


def per_group_nms(
    detections: list[Detection],
    iou_threshold: float = 0.5,
) -> list[Detection]:
    """Run greedy NMS independently per semantic group to collapse synonym duplicates."""
    if not detections:
        return []

    by_group: dict[str, list[Detection]] = {}
    for det in detections:
        by_group.setdefault(det.group, []).append(det)

    kept: list[Detection] = []
    for group_dets in by_group.values():
        ordered = sorted(group_dets, key=lambda d: d.conf, reverse=True)
        group_kept: list[Detection] = []
        for cand in ordered:
            if all(compute_iou(cand.bbox, prev.bbox) < iou_threshold for prev in group_kept):
                group_kept.append(cand)
        kept.extend(group_kept)

    kept.sort(key=lambda d: d.conf, reverse=True)
    return kept


def exact_union_area_ratio(
    boxes: list[tuple[float, float, float, float]],
    width: int,
    height: int,
) -> float:
    """Compute exact 2D rectangle union area divided by image area via coordinate compression."""
    if width <= 0 or height <= 0 or not boxes:
        return 0.0

    clamped: list[tuple[float, float, float, float]] = []
    for box in boxes:
        cbox = _clamp_box(box, width, height)
        if cbox is not None:
            clamped.append(cbox)
    if not clamped:
        return 0.0

    xs = np.unique(
        np.asarray([coord for box in clamped for coord in (box[0], box[2])], dtype=np.float64)
    )
    ys = np.unique(
        np.asarray([coord for box in clamped for coord in (box[1], box[3])], dtype=np.float64)
    )
    if len(xs) < 2 or len(ys) < 2:
        return 0.0

    grid = np.zeros((len(ys) - 1, len(xs) - 1), dtype=bool)
    for x1, y1, x2, y2 in clamped:
        ix1 = int(np.searchsorted(xs, x1, side="left"))
        ix2 = int(np.searchsorted(xs, x2, side="left"))
        iy1 = int(np.searchsorted(ys, y1, side="left"))
        iy2 = int(np.searchsorted(ys, y2, side="left"))
        if ix2 > ix1 and iy2 > iy1:
            grid[iy1:iy2, ix1:ix2] = True

    dx = np.diff(xs)
    dy = np.diff(ys)
    cell_areas = np.outer(dy, dx)
    union_area = float(cell_areas[grid].sum())
    img_area = float(width) * float(height)
    return float(min(max(union_area / img_area, 0.0), 1.0))


def _flatten_vocabulary(
    vocabulary: dict[str, tuple[str, ...]],
) -> tuple[list[str], dict[str, str]]:
    flat_prompts: list[str] = []
    prompt_to_group: dict[str, str] = {}
    for group, prompts in vocabulary.items():
        for prompt in prompts:
            norm_prompt = prompt.strip().lower()
            if norm_prompt not in prompt_to_group:
                flat_prompts.append(norm_prompt)
                prompt_to_group[norm_prompt] = group
    return flat_prompts, prompt_to_group


def resolve_prompt_groups(
    raw_label: str,
    vocabulary: dict[str, tuple[str, ...]] = OBJECT_VOCABULARY,
) -> list[str]:
    """Map a GroundingDINO free-text label string to matching semantic group names."""
    cleaned = re.sub(r"\s+", " ", str(raw_label).strip().lower()).strip(".,;:!?\"'()[]{}")
    if not cleaned:
        return []

    flat_prompts, prompt_to_group = _flatten_vocabulary(vocabulary)
    if cleaned in prompt_to_group:
        return [prompt_to_group[cleaned]]

    matched_groups: list[str] = []
    remaining = cleaned
    for prompt in sorted(flat_prompts, key=len, reverse=True):
        pattern = re.compile(rf"\b{re.escape(prompt)}\b")
        if pattern.search(remaining):
            group = prompt_to_group[prompt]
            if group not in matched_groups:
                matched_groups.append(group)
            remaining = pattern.sub(" ", remaining)
    return matched_groups


def summarize_detections(
    detections: list[Detection],
    width: int,
    height: int,
    nms_iou: float = 0.5,
) -> dict[str, float]:
    """Aggregate filtered detections into the fixed 44-feature semantic dictionary."""
    feats = empty_object_features()
    if width <= 0 or height <= 0 or not detections:
        return feats

    valid_dets: list[Detection] = []
    for det in detections:
        cbox = _clamp_box(det.bbox, width, height)
        if cbox is not None:
            valid_dets.append(
                Detection(
                    group=det.group,
                    label=det.label,
                    conf=float(det.conf),
                    bbox=cbox,
                )
            )

    if not valid_dets:
        return feats

    kept = per_group_nms(valid_dets, iou_threshold=nms_iou)
    if not kept:
        return feats

    img_area = float(width) * float(height)
    all_boxes = [d.bbox for d in kept]
    box_areas = [((b[2] - b[0]) * (b[3] - b[1])) / img_area for b in all_boxes]
    max_idx = int(np.argmax(box_areas))
    main_box = all_boxes[max_idx]

    feats["obj_total_count"] = float(len(kept))
    feats["obj_total_area"] = exact_union_area_ratio(all_boxes, width, height)
    feats["obj_max_area"] = float(box_areas[max_idx])
    feats["obj_mean_conf"] = float(np.mean([d.conf for d in kept]))
    feats["obj_main_cx"] = float(((main_box[0] + main_box[2]) * 0.5) / float(width))
    feats["obj_main_cy"] = float(((main_box[1] + main_box[3]) * 0.5) / float(height))

    by_group: dict[str, list[Detection]] = {}
    for det in kept:
        by_group.setdefault(det.group, []).append(det)

    feats["obj_unique_groups"] = float(len(by_group))

    total_n = float(len(kept))
    entropy = 0.0
    for grp_dets in by_group.values():
        p = len(grp_dets) / total_n
        if p > 0.0:
            entropy -= p * math.log(p)
    feats["obj_entropy"] = float(max(0.0, entropy))

    for group in OBJECT_GROUPS:
        grp_dets = by_group.get(group)
        if not grp_dets:
            continue
        feats[f"obj_{group}_count"] = float(len(grp_dets))
        feats[f"obj_{group}_area"] = exact_union_area_ratio(
            [d.bbox for d in grp_dets], width, height
        )
        feats[f"obj_{group}_max_conf"] = float(max(d.conf for d in grp_dets))

    return feats


def _resolve_detector_device(device: Optional[str]) -> str:
    """Resolve detector execution device, falling back from XLA/TPU to CUDA or CPU."""
    dev = (device or default_device()).strip().lower()
    if dev in {"xla", "tpu"}:
        fallback = "cuda" if torch.cuda.is_available() else "cpu"
        print(
            f"[ObjectDetector] Device '{dev}' is not supported by object detectors; "
            f"falling back to '{fallback}'."
        )
        return fallback
    return dev


class OpenVocabDetector(ABC):
    """Abstract interface for batched open-vocabulary object detectors."""

    @abstractmethod
    def detect_batch(self, images: list[Image.Image]) -> list[list[Detection]]:
        """Run object detection on a batch of RGB PIL images."""


class YOLOWorldDetector(OpenVocabDetector):
    """Batched YOLO-World open-vocabulary detector backed by `ultralytics`."""

    DEFAULT_MODEL_NAME = "yolov8s-worldv2.pt"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        conf_threshold: float = 0.25,
        det_iou: float = 0.5,
        imgsz: int = 640,
        device: Optional[str] = None,
        vocabulary: dict[str, tuple[str, ...]] = OBJECT_VOCABULARY,
    ) -> None:
        try:
            from ultralytics import YOLOWorld  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "YOLOWorldDetector requires `ultralytics`. Install with: pip install -q ultralytics"
            ) from exc

        self.model_name = model_name
        self.conf_threshold = float(conf_threshold)
        self.det_iou = float(det_iou)
        self.imgsz = int(imgsz)
        self.device = _resolve_detector_device(device)
        self.vocabulary = vocabulary
        self.flat_prompts, self.prompt_to_group = _flatten_vocabulary(vocabulary)

        self.model = YOLOWorld(self.model_name)
        self.model.set_classes(self.flat_prompts)

    def detect_batch(self, images: list[Image.Image]) -> list[list[Detection]]:
        if not images:
            return []

        device_arg: Any = 0 if self.device == "cuda" else self.device
        results = self.model.predict(
            source=images,
            conf=self.conf_threshold,
            iou=self.det_iou,
            imgsz=self.imgsz,
            device=device_arg,
            half=(self.device == "cuda"),
            verbose=False,
        )

        batch_detections: list[list[Detection]] = []
        for res in results:
            dets: list[Detection] = []
            boxes = getattr(res, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                xyxy_list = boxes.xyxy.detach().cpu().tolist()
                conf_list = boxes.conf.detach().cpu().tolist()
                cls_list = boxes.cls.detach().cpu().tolist()
                for xyxy, score, cls_idx_raw in zip(xyxy_list, conf_list, cls_list):
                    cls_idx = int(cls_idx_raw)
                    if 0 <= cls_idx < len(self.flat_prompts):
                        prompt = self.flat_prompts[cls_idx]
                        group = self.prompt_to_group[prompt]
                        dets.append(
                            Detection(
                                group=group,
                                label=prompt,
                                conf=float(score),
                                bbox=(
                                    float(xyxy[0]),
                                    float(xyxy[1]),
                                    float(xyxy[2]),
                                    float(xyxy[3]),
                                ),
                            )
                        )
            batch_detections.append(dets)
        return batch_detections


class GroundingDINODetector(OpenVocabDetector):
    """Batched GroundingDINO zero-shot detector backed by HuggingFace `transformers`."""

    DEFAULT_MODEL_NAME = "IDEA-Research/grounding-dino-tiny"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        conf_threshold: float = 0.25,
        text_threshold: float = 0.25,
        device: Optional[str] = None,
        vocabulary: dict[str, tuple[str, ...]] = OBJECT_VOCABULARY,
    ) -> None:
        try:
            from transformers import (  # type: ignore[import-not-found]
                AutoModelForZeroShotObjectDetection,
                AutoProcessor,
            )
        except ImportError as exc:
            raise ImportError(
                "GroundingDINODetector requires `transformers`. "
                "Install with: pip install -U 'transformers>=4.49.0'"
            ) from exc

        self.model_name = model_name
        self.conf_threshold = float(conf_threshold)
        self.text_threshold = float(text_threshold)
        self.device = _resolve_detector_device(device)
        self.torch_device = torch.device(self.device)
        self.vocabulary = vocabulary
        self.flat_prompts, _ = _flatten_vocabulary(vocabulary)
        self.prompt_text = ". ".join(self.flat_prompts) + "."

        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_name)
        self.model.to(self.torch_device)
        self.model.eval()

    @torch.no_grad()
    def detect_batch(self, images: list[Image.Image]) -> list[list[Detection]]:
        if not images:
            return []

        texts = [self.prompt_text] * len(images)
        inputs = self.processor(images=images, text=texts, return_tensors="pt").to(
            self.torch_device
        )

        if self.torch_device.type == "cuda":
            with torch.amp.autocast(device_type="cuda"):
                outputs = self.model(**inputs)
        else:
            outputs = self.model(**inputs)

        target_sizes = [(img.height, img.width) for img in images]
        post_fn = self.processor.post_process_grounded_object_detection
        sig_params = inspect.signature(post_fn).parameters
        post_kwargs: dict[str, Any] = {"target_sizes": target_sizes}
        if "threshold" in sig_params:
            post_kwargs["threshold"] = self.conf_threshold
        elif "box_threshold" in sig_params:
            post_kwargs["box_threshold"] = self.conf_threshold
        if "text_threshold" in sig_params:
            post_kwargs["text_threshold"] = self.text_threshold

        # GroundingDINO post-processing expects `input_ids` across transformers 4.40-4.5x+.
        if "input_ids" in sig_params and "input_ids" in inputs:
            post_kwargs["input_ids"] = inputs["input_ids"]

        results = post_fn(outputs, **post_kwargs)

        batch_detections: list[list[Detection]] = []
        for res in results:
            dets: list[Detection] = []
            boxes = res["boxes"].detach().cpu().tolist()
            scores = res["scores"].detach().cpu().tolist()
            labels = res.get("text_labels") or res.get("labels") or []
            for box, score, raw_lbl in zip(boxes, scores, labels):
                groups = resolve_prompt_groups(str(raw_lbl), self.vocabulary)
                for grp in groups:
                    dets.append(
                        Detection(
                            group=grp,
                            label=str(raw_lbl),
                            conf=float(score),
                            bbox=(
                                float(box[0]),
                                float(box[1]),
                                float(box[2]),
                                float(box[3]),
                            ),
                        )
                    )
            batch_detections.append(dets)
        return batch_detections


def build_object_detector(
    backend: str = "yolo_world",
    model_name: Optional[str] = None,
    conf_threshold: float = 0.25,
    text_threshold: float = 0.25,
    imgsz: int = 640,
    device: Optional[str] = None,
    vocabulary: dict[str, tuple[str, ...]] = OBJECT_VOCABULARY,
) -> OpenVocabDetector:
    """Instantiate an open-vocabulary object detector backend (`yolo_world` or `grounding_dino`)."""
    norm_backend = backend.strip().lower().replace("-", "_")
    if norm_backend == "yolo_world":
        return YOLOWorldDetector(
            model_name=model_name or YOLOWorldDetector.DEFAULT_MODEL_NAME,
            conf_threshold=conf_threshold,
            imgsz=imgsz,
            device=device,
            vocabulary=vocabulary,
        )
    if norm_backend == "grounding_dino":
        return GroundingDINODetector(
            model_name=model_name or GroundingDINODetector.DEFAULT_MODEL_NAME,
            conf_threshold=conf_threshold,
            text_threshold=text_threshold,
            device=device,
            vocabulary=vocabulary,
        )
    raise ValueError(
        f"Unsupported object detector backend '{backend}'. Choose 'yolo_world' or 'grounding_dino'."
    )


def extract_object_features_single(
    image: str | Path | Image.Image,
    detector: OpenVocabDetector,
    nms_iou: float = 0.5,
) -> dict[str, float]:
    """Extract the 44 object features from a single image path or PIL Image."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as img:
            rgb = img.convert("RGB")
    else:
        rgb = image.convert("RGB")

    width, height = rgb.size
    detections = detector.detect_batch([rgb])[0]
    return summarize_detections(detections, width=width, height=height, nms_iou=nms_iou)


def _resolve_thumbnail_path(
    row: pd.Series,
    images_dir: Path,
    id_col: str = "video_id",
    image_col: str = "thumbnail_path",
) -> Optional[Path]:
    if image_col in row and pd.notna(row[image_col]):
        candidate = Path(str(row[image_col]))
        if candidate.is_file():
            return candidate
        rel_candidate = images_dir / candidate
        if rel_candidate.is_file():
            return rel_candidate

    vid = str(row[id_col])
    for ext in IMAGE_EXTENSIONS:
        candidate = images_dir / f"{vid}{ext}"
        if candidate.is_file():
            return candidate
    return None


def _flush_rows(
    out_path: Path,
    parts: list[pd.DataFrame],
    pending_rows: list[dict[str, Any]],
) -> None:
    if not pending_rows:
        return
    parts.append(pd.DataFrame(pending_rows))
    combined = pd.concat(parts, ignore_index=True)
    ordered_cols = [c for c in CSV_COLUMNS if c in combined.columns]
    extra_cols = [c for c in combined.columns if c not in ordered_cols]
    combined = combined[ordered_cols + extra_cols]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path, index=False)
    pending_rows.clear()


def extract_object_features_dataset(
    splits_csv: str | Path,
    images_dir: str | Path,
    output_csv: str | Path,
    backend: str = "yolo_world",
    model_name: Optional[str] = None,
    batch_size: Optional[int] = None,
    conf_threshold: float = 0.25,
    text_threshold: float = 0.25,
    nms_iou: float = 0.5,
    imgsz: int = 640,
    device: Optional[str] = None,
    id_col: str = "video_id",
    image_col: str = "thumbnail_path",
    limit: Optional[int] = None,
    checkpoint_every: int = 1000,
    force: bool = False,
    detector: Optional[OpenVocabDetector] = None,
) -> Path:
    """Batch-extract object features for every video in `splits_csv` with resume support."""
    splits_path = Path(splits_csv)
    images_root = Path(images_dir)
    out_path = Path(output_csv)

    df = pd.read_csv(splits_path)
    if id_col not in df.columns:
        raise KeyError(f"Column '{id_col}' not found in {splits_path}")
    df = df.drop_duplicates(subset=[id_col]).reset_index(drop=True)
    if limit is not None and limit > 0:
        df = df.iloc[:limit].reset_index(drop=True)

    done_df = pd.DataFrame()
    done_ids: set[str] = set()
    if out_path.is_file() and not force:
        done_df = pd.read_csv(out_path)
        if id_col in done_df.columns:
            done_ids = set(done_df[id_col].astype(str).tolist())

    todo_mask = ~df[id_col].astype(str).isin(done_ids)
    todo_df = df[todo_mask].reset_index(drop=True)
    print(
        f"[ObjectFeatures] total={len(df)} | already_done={len(done_ids)} | "
        f"to_process={len(todo_df)}"
    )

    if len(todo_df) == 0:
        if not out_path.is_file():
            out_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(columns=list(CSV_COLUMNS)).to_csv(out_path, index=False)
        return out_path

    resolved_detector = detector or build_object_detector(
        backend=backend,
        model_name=model_name,
        conf_threshold=conf_threshold,
        text_threshold=text_threshold,
        imgsz=imgsz,
        device=device,
    )
    resolved_bs = batch_size or (8 if backend.strip().lower().replace("-", "_") == "grounding_dino" else 32)
    resolved_bs = max(int(resolved_bs), 1)
    ckpt_every = max(int(checkpoint_every), 1)

    parts: list[pd.DataFrame] = [done_df] if len(done_df) > 0 and not force else []
    pending_rows: list[dict[str, Any]] = []
    processed = 0
    last_ckpt_count = 0

    for start in range(0, len(todo_df), resolved_bs):
        chunk = todo_df.iloc[start : start + resolved_bs]
        valid_records: list[tuple[str, Image.Image, int, int]] = []
        chunk_rows: dict[str, dict[str, Any]] = {}
        chunk_vids: list[str] = []

        for _, row in chunk.iterrows():
            vid = str(row[id_col])
            chunk_vids.append(vid)
            img_path = _resolve_thumbnail_path(row, images_root, id_col=id_col, image_col=image_col)
            if img_path is None:
                bad_row = {"video_id": vid, "obj_read_ok": 0, **empty_object_features()}
                chunk_rows[vid] = bad_row
                continue
            try:
                with Image.open(img_path) as img:
                    rgb = img.convert("RGB")
                valid_records.append((vid, rgb, rgb.width, rgb.height))
            except Exception:
                bad_row = {"video_id": vid, "obj_read_ok": 0, **empty_object_features()}
                chunk_rows[vid] = bad_row

        if valid_records:
            batch_imgs = [rec[1] for rec in valid_records]
            batch_dets = resolved_detector.detect_batch(batch_imgs)
            for (vid, _rgb, w, h), dets in zip(valid_records, batch_dets):
                feats = summarize_detections(dets, width=w, height=h, nms_iou=nms_iou)
                chunk_rows[vid] = {"video_id": vid, "obj_read_ok": 1, **feats}

        for vid in chunk_vids:
            pending_rows.append(chunk_rows[vid])

        processed += len(chunk_vids)
        if processed - last_ckpt_count >= ckpt_every:
            _flush_rows(out_path, parts, pending_rows)
            last_ckpt_count = processed
            print(f"  [ObjectFeatures] checkpoint {processed}/{len(todo_df)} -> {out_path}")

    _flush_rows(out_path, parts, pending_rows)
    print(f"[ObjectFeatures] saved {len(todo_df)} new row(s) -> {out_path}")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract open-vocabulary object detection features from YouTube thumbnails."
    )
    parser.add_argument("--splits-csv", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/object_features.csv"))
    parser.add_argument(
        "--backend",
        type=str,
        default="yolo_world",
        choices=["yolo_world", "grounding_dino"],
    )
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    extract_object_features_dataset(
        splits_csv=args.splits_csv,
        images_dir=args.images_dir,
        output_csv=args.out,
        backend=args.backend,
        model_name=args.model_name,
        batch_size=args.batch_size,
        conf_threshold=args.conf,
        text_threshold=args.text_threshold,
        nms_iou=args.nms_iou,
        imgsz=args.imgsz,
        device=args.device,
        limit=args.limit,
        checkpoint_every=args.checkpoint_every,
        force=args.force,
    )


if __name__ == "__main__":
    main()
