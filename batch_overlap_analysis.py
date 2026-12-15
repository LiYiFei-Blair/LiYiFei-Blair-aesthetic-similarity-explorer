"""
batch_overlap_analysis.py

Standalone, non-interactive companion to the "Dataset-wide algorithmic
agreement" panel in app.py. Runs the same computation from the command
line and writes the same cache file, so the analysis can be reproduced,
scripted, or re-run with a larger/different sample without opening the
Streamlit app — and so it can be referenced directly in the Method or
Appendix section of the thesis as a reproducible artefact.

Usage:
    python batch_overlap_analysis.py --sample 100 --top-k 5
    python batch_overlap_analysis.py --sample 100 --top-k 5 --seed 7

Output:
    rijksmuseum_dutch_paintings_genre_dataset/features/batch_overlap_stats.csv
    (long format: query_index, method_pair, shared_recommendations, overlap_ratio)

Also prints an aggregate summary table (mean / std / n per method pair)
to stdout, ready to paste into a results table.
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

DATASET_DIR = Path("rijksmuseum_dutch_paintings_genre_dataset")
FEATURE_DIR = DATASET_DIR / "features"
CSV_PATH = DATASET_DIR / "metadata_with_basic_features.csv"

COLOUR_FEATURE_PATH = FEATURE_DIR / "colour_features.npy"
PIXEL_FEATURE_PATH = FEATURE_DIR / "pixel_features.npy"
CNN_FEATURE_PATH = FEATURE_DIR / "cnn_features_resnet18.npy"
AESTHETIC_CACHE_PATH = FEATURE_DIR / "aesthetic_proxy_features.csv"
OUTPUT_PATH = FEATURE_DIR / "batch_overlap_stats.csv"

AESTHETIC_FEATURE_COLUMNS = [
    "brightness", "contrast", "saturation", "warmth", "darkness_ratio",
    "edge_density", "texture_roughness", "horizontal_energy",
    "vertical_energy", "directional_balance", "visual_density",
]


def cosine_similarity(query_vector, feature_matrix):
    query_norm = np.linalg.norm(query_vector)
    matrix_norms = np.linalg.norm(feature_matrix, axis=1)
    denominator = query_norm * matrix_norms
    denominator[denominator == 0] = 1e-8
    return np.dot(feature_matrix, query_vector) / denominator


def get_top_k(features, query_index, top_k):
    similarities = cosine_similarity(features[query_index], features)
    similarities[query_index] = -1
    top_indices = np.argsort(similarities)[::-1][:top_k]
    return top_indices


def standardize_feature_matrix(matrix):
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std[std == 0] = 1e-8
    return (matrix - mean) / std


def load_feature_matrices():
    matrices = {
        "Colour features": np.load(COLOUR_FEATURE_PATH),
        "Pixel-level features": np.load(PIXEL_FEATURE_PATH),
        "CNN embeddings": np.load(CNN_FEATURE_PATH),
    }
    if AESTHETIC_CACHE_PATH.exists():
        aesthetic_df = pd.read_csv(AESTHETIC_CACHE_PATH)
        raw = aesthetic_df[AESTHETIC_FEATURE_COLUMNS].to_numpy(dtype="float32")
        matrices["Aesthetic Affinity Lens"] = standardize_feature_matrix(raw)
    else:
        print(f"[warning] {AESTHETIC_CACHE_PATH} not found — running without the Aesthetic Affinity Lens.")
    return matrices


def run_batch_overlap(sample_indices, top_k, matrices):
    rows = []
    for query_index in sample_indices:
        query_index = int(query_index)
        results_this_query = {}
        for method_name, matrix in matrices.items():
            top_indices = get_top_k(matrix, query_index, top_k)
            results_this_query[method_name] = set(int(i) for i in top_indices)

        for a, b in itertools.combinations(matrices.keys(), 2):
            shared = len(results_this_query[a].intersection(results_this_query[b]))
            ratio = shared / top_k if top_k > 0 else 0
            rows.append({
                "query_index": query_index,
                "method_pair": f"{a} vs {b}",
                "shared_recommendations": shared,
                "overlap_ratio": ratio,
            })
    return pd.DataFrame(rows)


def summarise(long_df):
    summary = (
        long_df.groupby("method_pair")["overlap_ratio"]
        .agg(mean_overlap="mean", std_overlap="std", n_queries="count")
        .reset_index()
        .sort_values("mean_overlap", ascending=False)
    )
    summary["mean_overlap"] = summary["mean_overlap"].round(3)
    summary["std_overlap"] = summary["std_overlap"].fillna(0.0).round(3)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Batch overlap analysis across sampled query artworks.")
    parser.add_argument("--sample", type=int, default=50, help="Number of query images to sample.")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k recommendations per method.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--full", action="store_true", help="Use the entire dataset instead of a sample.")
    args = parser.parse_args()

    if not CSV_PATH.exists():
        raise SystemExit(f"Dataset metadata not found at {CSV_PATH}. Run this from the project root.")

    df = pd.read_csv(CSV_PATH)
    matrices = load_feature_matrices()

    rng = np.random.default_rng(seed=args.seed)
    if args.full:
        sample_indices = np.arange(len(df))
    else:
        sample_size = min(args.sample, len(df))
        sample_indices = rng.choice(len(df), size=sample_size, replace=False)

    print(f"Running batch overlap analysis on {len(sample_indices)} query images (top_k={args.top_k})...")
    long_df = run_batch_overlap(sample_indices, args.top_k, matrices)

    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    long_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved long-format results to {OUTPUT_PATH} ({len(long_df)} rows).")

    summary = summarise(long_df)
    print("\nSummary (mean overlap ratio per method pair):\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()