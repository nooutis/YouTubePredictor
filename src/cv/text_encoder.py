"""Paired Vision-Language text encoding (SigLIP 2 / SigLIP) for YouTube video titles."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.cv.config import default_device, resolve_torch_device

DEFAULT_TEXT_MODEL_NAME = "google/siglip2-base-patch16-384"
FALLBACK_TEXT_MODEL_NAME = "google/siglip-base-patch16-384"

_TEXT_ENCODER_CACHE: dict[tuple[str, str], tuple[Any, Any, str]] = {}


def _extract_text_tensor(out: Any) -> torch.Tensor:
    """Normalize HuggingFace text output across `transformers` versions."""
    if isinstance(out, torch.Tensor):
        return out
    pooler = getattr(out, "pooler_output", None)
    if isinstance(pooler, torch.Tensor):
        return pooler
    last_hidden = getattr(out, "last_hidden_state", None)
    if isinstance(last_hidden, torch.Tensor):
        return last_hidden[:, 0]
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], torch.Tensor):
        return out[0]
    raise TypeError(f"Unsupported text encoder output type: {type(out)!r}")


def _load_hf_text_encoder(
    model_name: str = DEFAULT_TEXT_MODEL_NAME,
    device_str: Optional[str] = None,
) -> tuple[Any, Any, str]:
    """Lazy-load and cache the HuggingFace text model and tokenizer."""
    resolved_dev = device_str or default_device()
    cache_key = (model_name, resolved_dev)
    if cache_key in _TEXT_ENCODER_CACHE:
        return _TEXT_ENCODER_CACHE[cache_key]

    try:
        from transformers import AutoModel, AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Encoding raw video titles requires `transformers` and `sentencepiece`. "
            "Install with: pip install -U 'transformers>=4.49.0' sentencepiece"
        ) from exc

    target_device, _ = resolve_torch_device(resolved_dev)
    candidates = [model_name]
    if "siglip2" in model_name and FALLBACK_TEXT_MODEL_NAME not in candidates:
        candidates.append(FALLBACK_TEXT_MODEL_NAME)

    last_exc: Optional[Exception] = None
    for idx, candidate in enumerate(candidates):
        try:
            tokenizer = AutoTokenizer.from_pretrained(candidate)
            model = AutoModel.from_pretrained(candidate)
            model.to(target_device)
            model.eval()
            if idx > 0:
                print(
                    f"[TextEncoder] '{model_name}' unavailable ({last_exc}); "
                    f"falling back to '{candidate}'."
                )
            result = (model, tokenizer, candidate)
            _TEXT_ENCODER_CACHE[cache_key] = result
            _TEXT_ENCODER_CACHE[(candidate, resolved_dev)] = result
            return result
        except Exception as exc:
            last_exc = exc

    assert last_exc is not None
    raise last_exc


@torch.no_grad()
def encode_titles(
    titles: list[str],
    model_name: str = DEFAULT_TEXT_MODEL_NAME,
    batch_size: int = 128,
    device: Optional[str] = None,
    max_length: int = 64,
) -> tuple[np.ndarray, str]:
    """Encode raw video titles into L2-normalized float32 embeddings."""
    dev_str = device or default_device()
    model, tokenizer, resolved_name = _load_hf_text_encoder(model_name, dev_str)
    target_device = next(model.parameters()).device

    if not titles:
        hidden = int(
            getattr(
                getattr(model, "config", None),
                "projection_size",
                getattr(getattr(getattr(model, "config", None), "text_config", None), "hidden_size", 768),
            )
        )
        return np.zeros((0, hidden), dtype=np.float32), resolved_name

    # SigLIP 2 was trained on lowercased text.
    clean_titles = [
        str(t).lower() if "siglip2" in resolved_name else str(t) for t in titles
    ]

    chunks: list[np.ndarray] = []
    use_autocast = target_device.type == "cuda"
    for start in range(0, len(clean_titles), max(batch_size, 1)):
        batch_texts = clean_titles[start : start + max(batch_size, 1)]
        inputs = tokenizer(
            batch_texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        inputs = {k: v.to(target_device) for k, v in inputs.items()}
        if use_autocast:
            with torch.amp.autocast(device_type="cuda"):
                feats = _extract_text_tensor(model.get_text_features(**inputs))
        else:
            feats = _extract_text_tensor(model.get_text_features(**inputs))
        feats = F.normalize(feats.float(), p=2, dim=-1, eps=1e-8)
        chunks.append(feats.cpu().numpy().astype(np.float32))

    return np.concatenate(chunks, axis=0), resolved_name


def encode_single_title(
    title: str,
    model_name: str = DEFAULT_TEXT_MODEL_NAME,
    device: Optional[str] = None,
    max_length: int = 64,
) -> np.ndarray:
    """Encode a single video title string into a 1-D L2-normalized float32 vector."""
    embs, _ = encode_titles(
        [title],
        model_name=model_name,
        batch_size=1,
        device=device,
        max_length=max_length,
    )
    return embs[0]


def precompute_title_embeddings(
    meta_csv: str | Path,
    output_path: str | Path,
    video_ids: Optional[list[str] | set[str]] = None,
    model_name: str = DEFAULT_TEXT_MODEL_NAME,
    id_col: str = "video_id",
    title_col: str = "title",
    batch_size: int = 128,
    device: Optional[str] = None,
    force: bool = False,
) -> Path:
    """Encode titles from `meta_csv` and cache compressed embeddings to `.npz`."""
    out_path = Path(output_path)
    if out_path.is_file() and not force:
        return out_path

    df = pd.read_csv(meta_csv, usecols=[id_col, title_col])
    df = df.drop_duplicates(subset=[id_col]).reset_index(drop=True)
    if video_ids is not None:
        keep_ids = {str(v) for v in video_ids}
        df = df[df[id_col].astype(str).isin(keep_ids)].reset_index(drop=True)

    vids = df[id_col].astype(str).tolist()
    titles = df[title_col].fillna("").astype(str).tolist()

    embs, resolved_name = encode_titles(
        titles,
        model_name=model_name,
        batch_size=batch_size,
        device=device,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        video_ids=np.asarray(vids, dtype=str),
        embeddings=embs.astype(np.float16),
        text_model_name=np.asarray(resolved_name),
    )
    print(
        f"[TextEncoder] Saved {len(vids)} title embeddings ({embs.shape[1]}d, "
        f"model={resolved_name}) -> {out_path}"
    )
    return out_path


def load_title_embeddings(
    path: str | Path,
) -> tuple[dict[str, np.ndarray], int, str]:
    """Load precomputed title embeddings from `.npz` into a `{video_id: float32_vec}` map."""
    data = np.load(path, allow_pickle=False)
    vids = data["video_ids"]
    embs = data["embeddings"].astype(np.float32)
    text_model_name = (
        str(data["text_model_name"].item())
        if "text_model_name" in data
        else DEFAULT_TEXT_MODEL_NAME
    )
    emb_dim = int(embs.shape[1]) if embs.ndim == 2 else 0
    mapping = {str(v): embs[i] for i, v in enumerate(vids)}
    return mapping, emb_dim, text_model_name
