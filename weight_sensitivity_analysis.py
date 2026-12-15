"""
Measures how sensitive the Aesthetic Affinity Lens's top-k output is to
each of its four weights (atmosphere, texture, rhythm, cnn). For each
weight in turn, the script holds the other three weights fixed (equal to
each other, summing with the varied weight to 1.0) and sweeps the varied
weight from 0.0 to 1.0 in steps of 0.1, recording the top-k recommendation
set at each step for a sample of query images.

Two things are reported:
  1. Overlap between each step and the immediately preceding step
     ("local sensitivity" — does a small slider move change the result?)
  2. Overlap between each step and the two extremes, weight=0 and weight=1
     ("global sensitivity" — how different is the result at the far ends
     of the slider compared to a given point?)

A weight whose curve stays near 1.0 across all steps means the interface
control does very little in practice; a weight whose curve drops quickly
means small slider movements meaningfully change the recommendations.

Usage:
    python weight_sensitivity_analysis.py --sample 30 --top-k 5

Output:
    rijksmuseum_dutch_paintings_genre_dataset/features/weight_sensitivity.csv
    (columns: varied_weight, step_value, query_index, overlap_vs_prev_step,
    overlap_vs_weight_0, overlap_vs_weight_1)

Also prints a summary table (mean overlap_vs_prev_step per varied weight,
averaged across all steps and queries) to stdout.
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

DATASET_DIR = Path("rijksmuseum_dutch_paintings_genre_dataset")
FEATURE_DIR = DATASET_DIR / "features"
CSV_PATH = DATASET_DIR / "metadata_with_basic_features.csv"

CNN_FEATURE_PATH = FEATURE_DIR / "cnn_features_resnet18.npy"
AESTHETIC_CACHE_PATH = FEATURE_DIR / "aesthetic_proxy_features.csv"
OUTPUT_PATH = FEATURE_DIR / "weight_sensitivity.csv"

AESTHETIC_FEATURE_COLUMNS = [
    "brightness", "contrast", "saturation", "warmth", "darkness_ratio",
    "edge_density", "texture_roughness", "horizontal_energy",
    "vertical_energy", "directional_balance", "visual_density",
]

AESTHETIC_DIMENSIONS = {
    "atmosphere": ["brightness", "contrast", "saturation", "warmth", "darkness_ratio"],
    "texture": ["edge_density", "texture_roughness", "visual_density"],
    "rhythm": ["horizontal_energy", "vertical_energy", "directional_balance", "visual_density"],
}

WEIGHT_NAMES = ["atmosphere", "texture", "rhythm", "cnn"]


def cosine_similarity(query_vector, feature_matrix):
    query_norm = np.linalg.norm(query_vector)
    matrix_norms = np.linalg.norm(feature_matrix, axis=1)
    denominator = query_norm * matrix_norms
    denominator[denominator == 0] = 1e-8
    return np.dot(feature_matrix, query_vector) / denominator


def standardize(matrix):
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std[std == 0] = 1e-8
    return (matrix - mean) / std


def dimension_similarity(query_raw, matrix_raw, columns):
    idx = [AESTHETIC_FEATURE_COLUMNS.index(c) for c in columns]
    sub_matrix = standardize(matrix_raw[:, idx])
    sub_query = (query_raw[idx] - matrix_raw[:, idx].mean(axis=0)) / (matrix_raw[:, idx].std(axis=0) + 1e-8)
    return cosine_similarity(sub_query, sub_matrix)


def get_top_k_for_weights(query_index, aesthetic_raw, cnn_matrix, weights, top_k, exclude_self=True):
    atmosphere_sim = dimension_similarity(aesthetic_raw[query_index], aesthetic_raw, AESTHETIC_DIMENSIONS["atmosphere"])
    texture_sim = dimension_similarity(aesthetic_raw[query_index], aesthetic_raw, AESTHETIC_DIMENSIONS["texture"])
    rhythm_sim = dimension_similarity(aesthetic_raw[query_index], aesthetic_raw, AESTHETIC_DIMENSIONS["rhythm"])
    cnn_sim = cosine_similarity(cnn_matrix[query_index], cnn_matrix)

    combined = (
        weights["atmosphere"] * atmosphere_sim
        + weights["texture"] * texture_sim
        + weights["rhythm"] * rhythm_sim
        + weights["cnn"] * cnn_sim
    )
    if exclude_self:
        combined[query_index] = -1
    top_indices = np.argsort(combined)[::-1][:top_k]
    return set(int(i) for i in top_indices)


def build_weight_dict(varied_name, varied_value):
    remaining = 1.0 - varied_value
    other_names = [w for w in WEIGHT_NAMES if w != varied_name]
    share = remaining / 3 if remaining > 0 else 0.0
    weights = {w: share for w in other_names}
    weights[varied_name] = varied_value
    return weights


def overlap(set_a, set_b, top_k):
    return len(set_a.intersection(set_b)) / top_k if top_k > 0 else 0.0


def main():
    parser = argparse.ArgumentParser(description="Weight sensitivity analysis for the Aesthetic Affinity Lens.")
    parser.add_argument("--sample", type=int, default=30, help="Number of query images to sample.")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k recommendations.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--step", type=float, default=0.1, help="Weight increment.")
    args = parser.parse_args()

    if not AESTHETIC_CACHE_PATH.exists():
        raise SystemExit(f"{AESTHETIC_CACHE_PATH} not found. Build the aesthetic feature cache first.")

    df = pd.read_csv(CSV_PATH)
    aesthetic_df = pd.read_csv(AESTHETIC_CACHE_PATH)
    aesthetic_raw = aesthetic_df[AESTHETIC_FEATURE_COLUMNS].to_numpy(dtype="float32")
    cnn_matrix = np.load(CNN_FEATURE_PATH)

    rng = np.random.default_rng(seed=args.seed)
    sample_size = min(args.sample, len(df))
    sample_indices = rng.choice(len(df), size=sample_size, replace=False)

    steps = np.round(np.arange(0.0, 1.0 + 1e-9, args.step), 2)
    rows = []

    for varied_name in WEIGHT_NAMES:
        print(f"Sweeping weight: {varied_name}")
        for query_index in sample_indices:
            query_index = int(query_index)
            step_sets = {}
            for step_value in steps:
                weights = build_weight_dict(varied_name, step_value)
                step_sets[step_value] = get_top_k_for_weights(
                    query_index, aesthetic_raw, cnn_matrix, weights, args.top_k
                )

            set_at_0 = step_sets[steps[0]]
            set_at_1 = step_sets[steps[-1]]
            prev_set = None
            for step_value in steps:
                current_set = step_sets[step_value]
                overlap_vs_prev = overlap(current_set, prev_set, args.top_k) if prev_set is not None else None
                rows.append({
                    "varied_weight": varied_name,
                    "step_value": step_value,
                    "query_index": query_index,
                    "overlap_vs_prev_step": overlap_vs_prev,
                    "overlap_vs_weight_0": overlap(current_set, set_at_0, args.top_k),
                    "overlap_vs_weight_1": overlap(current_set, set_at_1, args.top_k),
                })
                prev_set = current_set

    result_df = pd.DataFrame(rows)
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved detailed results to {OUTPUT_PATH} ({len(result_df)} rows).")

    summary = (
        result_df.dropna(subset=["overlap_vs_prev_step"])
        .groupby("varied_weight")["overlap_vs_prev_step"]
        .agg(mean_local_stability="mean", std="std")
        .reset_index()
    )
    end_to_end = (
        result_df[result_df["step_value"].isin([steps[0], steps[-1]])]
        .groupby("varied_weight")["overlap_vs_weight_0"]
        .apply(lambda s: s.iloc[-1] if len(s) else np.nan)
    )
    print("\nSummary — mean overlap between adjacent weight steps (higher = less sensitive):\n")
    print(summary.to_string(index=False))
    print(
        "\nInterpretation: mean_local_stability close to 1.0 means moving the "
        "slider by one step rarely changes the top-k results; values well "
        "below 1.0 mean the slider has a visible, immediate effect."
    )


if __name__ == "__main__":
    main()