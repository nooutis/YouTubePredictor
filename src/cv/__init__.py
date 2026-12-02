"""Part 2 package for the YouTube thumbnail computer vision model.

Re-exports configuration, dataset, model, training, and inference utilities so
Kaggle notebooks and Persona 3's app can import them from `src.cv` directly.
"""

from src.cv.config import (
    BATCH_SIZE,
    EPOCHS,
    IMG_SIZE,
    LR,
    MODEL_NAME,
    SEED,
    CVConfig,
    default_device,
    resolve_torch_device,
    seed_everything,
)
from src.cv.dataset import (
    DEFAULT_IMAGE_FEATURE_COLS,
    DEFAULT_TABULAR_COLS,
    ThumbnailDataset,
    build_transforms,
)
from src.cv.inference import (
    load_ensemble,
    load_model,
    predict,
    predict_ensemble,
    predict_thumbnail,
)
from src.cv.model import ThumbnailRegressor
from src.cv.object_analysis import analyze_object_features
from src.cv.object_features import (
    DEFAULT_OBJECT_FEATURE_COLS,
    OBJECT_GROUPS,
    OBJECT_VOCABULARY,
    build_object_detector,
    extract_object_features_dataset,
    extract_object_features_single,
)
from src.cv.text_encoder import (
    encode_single_title,
    encode_titles,
    load_title_embeddings,
    precompute_title_embeddings,
)
from src.cv.train import run_training, train_one_epoch, validate

__all__ = [
    "BATCH_SIZE",
    "CVConfig",
    "DEFAULT_IMAGE_FEATURE_COLS",
    "DEFAULT_OBJECT_FEATURE_COLS",
    "DEFAULT_TABULAR_COLS",
    "EPOCHS",
    "IMG_SIZE",
    "LR",
    "MODEL_NAME",
    "OBJECT_GROUPS",
    "OBJECT_VOCABULARY",
    "SEED",
    "ThumbnailDataset",
    "ThumbnailRegressor",
    "analyze_object_features",
    "build_object_detector",
    "build_transforms",
    "default_device",
    "encode_single_title",
    "encode_titles",
    "extract_object_features_dataset",
    "extract_object_features_single",
    "load_ensemble",
    "load_model",
    "load_title_embeddings",
    "precompute_title_embeddings",
    "predict",
    "predict_ensemble",
    "predict_thumbnail",
    "resolve_torch_device",
    "run_training",
    "seed_everything",
    "train_one_epoch",
    "validate",
]
