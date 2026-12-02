"""Confounder-controlled statistical analysis of thumbnail object features vs. video views.

Measures raw, within-category, and within-channel associations between semantic
object detections (`object_features.csv`) and normalized performance (`y`, `y_top`),
controlling for channel size (`log_subscribers`) and video category.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.cv.object_features import DEFAULT_OBJECT_FEATURE_COLS, OBJECT_GROUPS


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or len(y) < 2:
        return 0.0
    xc = x.astype(np.float64) - float(np.mean(x))
    yc = y.astype(np.float64) - float(np.mean(y))
    denom = float(np.sqrt(np.sum(xc * xc) * np.sum(yc * yc)))
    return float(np.sum(xc * yc) / denom) if denom > 1e-12 else 0.0


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or len(y) < 2:
        return 0.0
    rx = pd.Series(x).rank(method="average").to_numpy(dtype=np.float64)
    ry = pd.Series(y).rank(method="average").to_numpy(dtype=np.float64)
    return _pearson(rx, ry)


def _welch_diff_ci95(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    if len(a) == 0 or len(b) == 0:
        return float("nan"), float("nan")
    diff = float(np.mean(a) - np.mean(b))
    if len(a) < 2 or len(b) < 2:
        return diff, float("nan")
    se = float(np.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b)))
    return diff, float(1.96 * se)


def _build_control_matrix(
    df: pd.DataFrame,
    control_cols: Optional[list[str]] = None,
) -> np.ndarray:
    """Build an OLS design matrix with intercept, numeric controls, and category dummies."""
    n = len(df)
    cols: list[np.ndarray] = [np.ones((n, 1), dtype=np.float64)]

    for col in control_cols or []:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        med = float(series.median()) if series.notna().any() else 0.0
        vals = series.fillna(med).to_numpy(dtype=np.float64)
        if float(np.std(vals)) > 1e-12:
            cols.append(vals.reshape(-1, 1))

    if "category" in df.columns and df["category"].nunique(dropna=True) > 1:
        cat_dummies = pd.get_dummies(
            df["category"].fillna("<UNK>").astype(str),
            drop_first=True,
            dtype=np.float64,
        )
        if cat_dummies.shape[1] > 0:
            cols.append(cat_dummies.to_numpy(dtype=np.float64))

    return np.hstack(cols) if len(cols) > 1 else cols[0]


def _residualize_vector(values: np.ndarray, design_matrix: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return values.astype(np.float64)
    y = values.astype(np.float64)
    beta, *_ = np.linalg.lstsq(design_matrix, y, rcond=None)
    return y - design_matrix @ beta


def _residualize_y(
    df: pd.DataFrame,
    target_col: str = "y",
    control_cols: Optional[list[str]] = None,
) -> np.ndarray:
    """OLS-residualize `target_col` on `control_cols` and category indicators."""
    design_matrix = _build_control_matrix(df, control_cols=control_cols)
    y = pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=np.float64)
    return _residualize_vector(y, design_matrix)


def analyze_object_features(
    splits_csv: str | Path,
    object_features_csv: str | Path,
    features_csv: Optional[str | Path] = None,
    output_dir: Optional[str | Path] = None,
    split_filter: Optional[str] = None,
    min_group_samples: int = 20,
) -> dict[str, pd.DataFrame]:
    """Analyze how detected semantic object groups and layout features relate to views."""
    splits_df = pd.read_csv(splits_csv)
    if split_filter is not None and "split" in splits_df.columns:
        splits_df = splits_df[splits_df["split"] == split_filter].reset_index(drop=True)

    splits_df["y"] = pd.to_numeric(splits_df["y"], errors="coerce")
    splits_df["y_top"] = pd.to_numeric(splits_df["y_top"], errors="coerce")
    splits_df = splits_df.dropna(subset=["video_id", "y", "y_top"]).reset_index(drop=True)
    splits_df["video_id"] = splits_df["video_id"].astype(str)

    obj_df = pd.read_csv(object_features_csv)
    obj_df["video_id"] = obj_df["video_id"].astype(str)
    obj_df = obj_df.drop_duplicates(subset=["video_id"]).reset_index(drop=True)

    df = splits_df.merge(obj_df, on="video_id", how="inner")
    if "obj_read_ok" in df.columns:
        df = df[pd.to_numeric(df["obj_read_ok"], errors="coerce").fillna(0) == 1].reset_index(
            drop=True
        )

    control_cols: list[str] = []
    if features_csv is not None and Path(features_csv).is_file():
        feat_df = pd.read_csv(features_csv)
        if "video_id" in feat_df.columns and "log_subscribers" in feat_df.columns:
            feat_df = feat_df[["video_id", "log_subscribers"]].drop_duplicates(
                subset=["video_id"]
            )
            feat_df["video_id"] = feat_df["video_id"].astype(str)
            df = df.merge(feat_df, on="video_id", how="left")
            control_cols.append("log_subscribers")

    if len(df) == 0:
        empty_results = {
            "group_summary": pd.DataFrame(),
            "feature_correlations": pd.DataFrame(),
            "category_breakdown": pd.DataFrame(),
        }
        return empty_results

    if "channel_title" in df.columns:
        df["y_c"] = df["y"] - df.groupby("channel_title")["y"].transform("mean")
        multi_channel = df.groupby("channel_title")["video_id"].transform("size") > 1
    else:
        df["y_c"] = df["y"] - float(df["y"].mean())
        multi_channel = pd.Series(False, index=df.index)

    design_matrix = _build_control_matrix(df, control_cols=control_cols)
    y_arr = df["y"].to_numpy(dtype=np.float64)
    y_top_arr = df["y_top"].to_numpy(dtype=np.float64)
    y_resid = _residualize_y(df, target_col="y", control_cols=control_cols)

    # 1. Per-group presence, within-category, and within-channel analysis.
    group_rows: list[dict[str, float | int | str]] = []
    for group in OBJECT_GROUPS:
        count_col = f"obj_{group}_count"
        area_col = f"obj_{group}_area"
        if count_col not in df.columns:
            continue

        counts = pd.to_numeric(df[count_col], errors="coerce").fillna(0.0)
        areas = (
            pd.to_numeric(df[area_col], errors="coerce").fillna(0.0)
            if area_col in df.columns
            else pd.Series(0.0, index=df.index)
        )
        present = (counts > 0).astype(int)
        pres_mask = present == 1
        abs_mask = present == 0
        n_present = int(pres_mask.sum())
        n_absent = int(abs_mask.sum())

        delta_y_raw, ci95_raw = (
            _welch_diff_ci95(
                y_arr[pres_mask.to_numpy()],
                y_arr[abs_mask.to_numpy()],
            )
            if n_present >= 2 and n_absent >= 2
            else (float("nan"), float("nan"))
        )
        delta_y_top_raw = (
            float(y_top_arr[pres_mask.to_numpy()].mean() - y_top_arr[abs_mask.to_numpy()].mean())
            if n_present >= 1 and n_absent >= 1
            else float("nan")
        )

        # Sample-weighted average within-category difference (categories with >=5 present & >=5 absent).
        cat_diffs: list[float] = []
        cat_weights: list[int] = []
        if "category" in df.columns:
            for _, grp in df.groupby("category"):
                grp_pres = counts.loc[grp.index] > 0
                n_gp = int(grp_pres.sum())
                n_ga = int((~grp_pres).sum())
                if n_gp >= 5 and n_ga >= 5:
                    y_grp = grp["y"].to_numpy(dtype=np.float64)
                    mask_np = grp_pres.to_numpy()
                    cat_diffs.append(float(y_grp[mask_np].mean() - y_grp[~mask_np].mean()))
                    cat_weights.append(len(grp))
        delta_y_within_category = (
            float(np.average(cat_diffs, weights=cat_weights)) if cat_diffs else float("nan")
        )

        # Within-channel difference restricted to multi-video channels where presence varies.
        if "channel_title" in df.columns:
            varies = present.groupby(df["channel_title"]).transform("nunique") > 1
            within_df = df[multi_channel & varies]
            within_pres = present.loc[within_df.index] == 1
            n_within_videos = int(len(within_df))
            n_within_channels = int(within_df["channel_title"].nunique()) if n_within_videos else 0
            if int(within_pres.sum()) >= 2 and int((~within_pres).sum()) >= 2:
                yc_vals = within_df["y_c"].to_numpy(dtype=np.float64)
                w_mask = within_pres.to_numpy()
                delta_y_within_channel, ci95_within_channel = _welch_diff_ci95(
                    yc_vals[w_mask], yc_vals[~w_mask]
                )
            else:
                delta_y_within_channel, ci95_within_channel = float("nan"), float("nan")
        else:
            n_within_videos = 0
            n_within_channels = 0
            delta_y_within_channel, ci95_within_channel = float("nan"), float("nan")

        area_vals = areas.to_numpy(dtype=np.float64)
        area_pearson_r = _pearson(area_vals, y_arr)
        area_partial_r = _pearson(_residualize_vector(area_vals, design_matrix), y_resid)

        group_rows.append(
            {
                "group": group,
                "presence_rate": float(n_present / len(df)),
                "n_present": n_present,
                "mean_count_when_present": float(counts[pres_mask].mean()) if n_present else 0.0,
                "mean_area_when_present": float(areas[pres_mask].mean()) if n_present else 0.0,
                "delta_y_raw": delta_y_raw,
                "ci95_raw": ci95_raw,
                "delta_y_top_raw": delta_y_top_raw,
                "delta_y_within_category": delta_y_within_category,
                "delta_y_within_channel": delta_y_within_channel,
                "ci95_within_channel": ci95_within_channel,
                "n_within_videos": n_within_videos,
                "n_within_channels": n_within_channels,
                "area_pearson_r": area_pearson_r,
                "area_partial_r": area_partial_r,
            }
        )

    group_summary = pd.DataFrame(group_rows)
    if len(group_summary) > 0:
        sort_within = group_summary["delta_y_within_channel"].abs().fillna(-1.0)
        sort_raw = group_summary["delta_y_raw"].abs().fillna(-1.0)
        group_summary = (
            group_summary.assign(_s1=sort_within, _s2=sort_raw)
            .sort_values(["_s1", "_s2"], ascending=[False, False])
            .drop(columns=["_s1", "_s2"])
            .reset_index(drop=True)
        )

    # 2. Correlation profile across all 44 object features.
    corr_rows: list[dict[str, float | str]] = []
    for col in DEFAULT_OBJECT_FEATURE_COLS:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        corr_rows.append(
            {
                "feature": col,
                "nonzero_rate": float((vals != 0.0).mean()),
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "pearson_r_y": _pearson(vals, y_arr),
                "spearman_r_y": _spearman(vals, y_arr),
                "partial_r_y": _pearson(_residualize_vector(vals, design_matrix), y_resid),
                "pearson_r_y_top": _pearson(vals, y_top_arr),
            }
        )
    feature_correlations = pd.DataFrame(corr_rows)
    if len(feature_correlations) > 0:
        feature_correlations = (
            feature_correlations.assign(_abs_pr=feature_correlations["partial_r_y"].abs())
            .sort_values("_abs_pr", ascending=False)
            .drop(columns=["_abs_pr"])
            .reset_index(drop=True)
        )

    # 3. Category x object group breakdown.
    cat_rows: list[dict[str, float | int | str]] = []
    if "category" in df.columns:
        for cat, grp in df.groupby("category"):
            n_cat = int(len(grp))
            y_grp = grp["y"].to_numpy(dtype=np.float64)
            top_grp = grp["y_top"].to_numpy(dtype=np.float64)
            for group in OBJECT_GROUPS:
                count_col = f"obj_{group}_count"
                if count_col not in grp.columns:
                    continue
                pres = (pd.to_numeric(grp[count_col], errors="coerce").fillna(0.0) > 0).to_numpy()
                n_pres = int(pres.sum())
                n_abs = n_cat - n_pres
                if n_pres < min_group_samples or n_abs < min_group_samples:
                    continue
                delta_y, ci95 = _welch_diff_ci95(y_grp[pres], y_grp[~pres])
                delta_top = float(top_grp[pres].mean() - top_grp[~pres].mean())
                cat_rows.append(
                    {
                        "category": str(cat),
                        "group": group,
                        "n_cat": n_cat,
                        "n_present": n_pres,
                        "presence_rate": float(n_pres / n_cat),
                        "delta_y": delta_y,
                        "ci95": ci95,
                        "delta_y_top": delta_top,
                    }
                )
    category_breakdown = pd.DataFrame(cat_rows)
    if len(category_breakdown) > 0:
        category_breakdown = category_breakdown.sort_values(
            ["category", "delta_y"], ascending=[True, False]
        ).reset_index(drop=True)

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        group_summary.to_csv(out_dir / "object_group_summary.csv", index=False)
        feature_correlations.to_csv(out_dir / "object_feature_correlations.csv", index=False)
        category_breakdown.to_csv(out_dir / "object_category_breakdown.csv", index=False)

    print(
        f"[ObjectAnalysis] videos={len(df):,} | controls={control_cols + (['category'] if 'category' in df.columns else [])}"
    )
    if len(group_summary) > 0:
        cols_to_show = [
            "group",
            "presence_rate",
            "n_present",
            "delta_y_raw",
            "delta_y_within_category",
            "delta_y_within_channel",
            "area_partial_r",
        ]
        print(group_summary[cols_to_show].to_string(index=False, float_format=lambda v: f"{v:+.4f}" if abs(v) < 10 else f"{v:.1f}"))

    return {
        "group_summary": group_summary,
        "feature_correlations": feature_correlations,
        "category_breakdown": category_breakdown,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze confounder-controlled associations between thumbnail objects and views."
    )
    parser.add_argument("--splits-csv", type=Path, default=Path("data/split.csv"))
    parser.add_argument(
        "--object-features-csv", type=Path, default=Path("data/object_features.csv")
    )
    parser.add_argument("--features-csv", type=Path, default=Path("data/features.csv"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--min-group-samples", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    analyze_object_features(
        splits_csv=args.splits_csv,
        object_features_csv=args.object_features_csv,
        features_csv=args.features_csv,
        output_dir=args.output_dir,
        split_filter=args.split,
        min_group_samples=args.min_group_samples,
    )


if __name__ == "__main__":
    main()
