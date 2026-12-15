from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image


# =========================
# Settings
# =========================

DATASET_DIR = Path("rijksmuseum_dutch_paintings_genre_dataset")
IMAGE_DIR = DATASET_DIR / "images"
CSV_PATH = DATASET_DIR / "rijksmuseum_metadata.csv"

FEATURE_DIR = DATASET_DIR / "features"
FEATURE_DIR.mkdir(exist_ok=True)

COLOUR_FEATURE_PATH = FEATURE_DIR / "colour_features.npy"
PIXEL_FEATURE_PATH = FEATURE_DIR / "pixel_features.npy"
UPDATED_CSV_PATH = DATASET_DIR / "metadata_with_basic_features.csv"

IMAGE_SIZE_FOR_PIXEL = (64, 64)
COLOUR_BINS = 8


# =========================
# Helper functions
# =========================

def load_image(image_path):
    try:
        img = Image.open(image_path).convert("RGB")
        return img
    except Exception as e:
        print(f"Could not open {image_path}: {e}")
        return None


def extract_colour_histogram(img, bins=8):
    """
    Extract RGB colour histogram.
    This represents the colour distribution of the image.
    """
    img_array = np.array(img)

    hist_r, _ = np.histogram(img_array[:, :, 0], bins=bins, range=(0, 256), density=True)
    hist_g, _ = np.histogram(img_array[:, :, 1], bins=bins, range=(0, 256), density=True)
    hist_b, _ = np.histogram(img_array[:, :, 2], bins=bins, range=(0, 256), density=True)

    feature = np.concatenate([hist_r, hist_g, hist_b])

    # Normalise feature vector
    norm = np.linalg.norm(feature)
    if norm > 0:
        feature = feature / norm

    return feature


def extract_pixel_feature(img, size=(64, 64)):
    """
    Resize image and flatten pixel values.
    This is a low-level visual representation.
    """
    img_resized = img.resize(size)
    arr = np.array(img_resized).astype(np.float32) / 255.0
    feature = arr.flatten()

    # Normalise feature vector
    norm = np.linalg.norm(feature)
    if norm > 0:
        feature = feature / norm

    return feature


def main():
    df = pd.read_csv(CSV_PATH)

    colour_features = []
    pixel_features = []
    valid_rows = []

    print("Starting basic feature extraction...")

    for index, row in df.iterrows():
        image_path = Path(row["local_path"])

        if not image_path.exists():
            print(f"Missing image: {image_path}")
            continue

        img = load_image(image_path)

        if img is None:
            continue

        colour_feature = extract_colour_histogram(img, bins=COLOUR_BINS)
        pixel_feature = extract_pixel_feature(img, size=IMAGE_SIZE_FOR_PIXEL)

        colour_features.append(colour_feature)
        pixel_features.append(pixel_feature)
        valid_rows.append(row)

        print(f"[{len(valid_rows)}] Extracted features: {row['title'][:60]}")

    colour_features = np.array(colour_features)
    pixel_features = np.array(pixel_features)

    valid_df = pd.DataFrame(valid_rows)

    np.save(COLOUR_FEATURE_PATH, colour_features)
    np.save(PIXEL_FEATURE_PATH, pixel_features)
    valid_df.to_csv(UPDATED_CSV_PATH, index=False)

    print("\nDone!")
    print(f"Valid images processed: {len(valid_df)}")
    print(f"Colour features shape: {colour_features.shape}")
    print(f"Pixel features shape: {pixel_features.shape}")
    print(f"Saved colour features to: {COLOUR_FEATURE_PATH}")
    print(f"Saved pixel features to: {PIXEL_FEATURE_PATH}")
    print(f"Saved updated metadata to: {UPDATED_CSV_PATH}")


if __name__ == "__main__":
    main()