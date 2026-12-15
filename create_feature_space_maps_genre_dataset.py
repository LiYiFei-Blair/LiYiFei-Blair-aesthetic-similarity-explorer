from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from PIL import Image


# =========================
# Settings
# =========================

DATASET_DIR = Path("rijksmuseum_dutch_paintings_genre_dataset")
FEATURE_DIR = DATASET_DIR / "features"

CSV_PATH = DATASET_DIR / "metadata_with_basic_features.csv"

COLOUR_FEATURE_PATH = FEATURE_DIR / "colour_features.npy"
PIXEL_FEATURE_PATH = FEATURE_DIR / "pixel_features.npy"
CNN_FEATURE_PATH = FEATURE_DIR / "cnn_features_resnet18.npy"

OUTPUT_DIR = DATASET_DIR / "feature_space_maps"
OUTPUT_DIR.mkdir(exist_ok=True)

THUMBNAIL_SIZE = 36


# =========================
# Helper functions
# =========================

def reduce_to_2d(features):
    """
    Use PCA to reduce high-dimensional image features into 2D coordinates.
    This creates a simple visual map of the feature space.
    """
    pca = PCA(n_components=2)
    coords = pca.fit_transform(features)

    explained_variance = pca.explained_variance_ratio_.sum()
    return coords, explained_variance


def normalise_coords(coords):
    """
    Normalise coordinates to 0-1 range for easier plotting with thumbnails.
    """
    min_vals = coords.min(axis=0)
    max_vals = coords.max(axis=0)
    range_vals = max_vals - min_vals
    range_vals[range_vals == 0] = 1e-8

    return (coords - min_vals) / range_vals


def load_thumbnail(image_path, size=36):
    img = Image.open(image_path).convert("RGB")
    img.thumbnail((size, size))

    canvas = Image.new("RGB", (size, size), "white")
    x = (size - img.width) // 2
    y = (size - img.height) // 2
    canvas.paste(img, (x, y))
    return np.array(canvas)


def plot_feature_space(df, coords, explained_variance, method_name, output_path):
    coords_norm = normalise_coords(coords)

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.set_title(
        f"{method_name} feature space map\nPCA explained variance: {explained_variance:.2f}",
        fontsize=14
    )

    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("PCA dimension 1")
    ax.set_ylabel("PCA dimension 2")

    # draw light scatter points first
    ax.scatter(coords_norm[:, 0], coords_norm[:, 1], s=12, alpha=0.4)

    # draw thumbnails
    for i, row in df.iterrows():
        image_path = row["local_path"]

        try:
            thumb = load_thumbnail(image_path, THUMBNAIL_SIZE)
        except Exception as e:
            print(f"Could not load thumbnail for {image_path}: {e}")
            continue

        x = coords_norm[i, 0]
        y = coords_norm[i, 1]

        ax.imshow(
            thumb,
            extent=[
                x - 0.018,
                x + 0.018,
                y - 0.018,
                y + 0.018
            ],
            zorder=2
        )

    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

    print(f"Saved: {output_path}")


def main():
    df = pd.read_csv(CSV_PATH)

    feature_sets = {
        "Colour features": np.load(COLOUR_FEATURE_PATH),
        "Pixel-level features": np.load(PIXEL_FEATURE_PATH),
        "CNN embeddings ResNet18": np.load(CNN_FEATURE_PATH),
    }

    for method_name, features in feature_sets.items():
        print(f"\nCreating PCA map for: {method_name}")
        print(f"Feature shape: {features.shape}")

        coords, explained_variance = reduce_to_2d(features)

        safe_name = (
            method_name.lower()
            .replace(" ", "_")
            .replace("-", "_")
            .replace("/", "_")
        )

        output_path = OUTPUT_DIR / f"feature_space_{safe_name}.png"

        plot_feature_space(
            df=df,
            coords=coords,
            explained_variance=explained_variance,
            method_name=method_name,
            output_path=output_path
        )

    print("\nDone!")
    print(f"Feature space maps saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()