from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


# =========================
# Settings
# =========================

DATASET_DIR = Path("rijksmuseum_dutch_paintings_dataset")
FEATURE_DIR = DATASET_DIR / "features"

CSV_PATH = DATASET_DIR / "metadata_with_basic_features.csv"
COLOUR_FEATURE_PATH = FEATURE_DIR / "colour_features.npy"
PIXEL_FEATURE_PATH = FEATURE_DIR / "pixel_features.npy"

OUTPUT_DIR = DATASET_DIR / "similarity_tests"
OUTPUT_DIR.mkdir(exist_ok=True)

QUERY_INDEX = 0
TOP_K = 5
THUMB_SIZE = 180


# =========================
# Helper functions
# =========================

def cosine_similarity(query_vector, feature_matrix):
    query_norm = np.linalg.norm(query_vector)
    matrix_norms = np.linalg.norm(feature_matrix, axis=1)

    denominator = query_norm * matrix_norms
    denominator[denominator == 0] = 1e-8

    similarities = np.dot(feature_matrix, query_vector) / denominator
    return similarities


def get_top_k(similarities, query_index, top_k=5):
    similarities = similarities.copy()
    similarities[query_index] = -1  # exclude the query image itself
    top_indices = np.argsort(similarities)[::-1][:top_k]
    return top_indices, similarities[top_indices]


def load_thumbnail(image_path, size=180):
    img = Image.open(image_path).convert("RGB")
    img.thumbnail((size, size))
    canvas = Image.new("RGB", (size, size), "white")
    x = (size - img.width) // 2
    y = (size - img.height) // 2
    canvas.paste(img, (x, y))
    return canvas


def make_result_sheet(df, query_index, colour_indices, colour_scores, pixel_indices, pixel_scores):
    title_height = 60
    label_height = 50
    row_height = THUMB_SIZE + label_height
    width = (TOP_K + 1) * THUMB_SIZE
    height = title_height + 2 * row_height

    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    query_title = str(df.iloc[query_index]["title"])[:80]
    draw.text((10, 10), f"Query image index {query_index}: {query_title}", fill="black")

    # Query image, shown once at left for each row
    query_path = df.iloc[query_index]["local_path"]
    query_thumb = load_thumbnail(query_path, THUMB_SIZE)

    # Row 1: colour
    y1 = title_height
    draw.text((10, y1 + 5), "Colour similarity", fill="black")
    canvas.paste(query_thumb, (0, y1 + label_height))

    for rank, (idx, score) in enumerate(zip(colour_indices, colour_scores), start=1):
        x = rank * THUMB_SIZE
        img = load_thumbnail(df.iloc[idx]["local_path"], THUMB_SIZE)
        canvas.paste(img, (x, y1 + label_height))
        label = f"{rank}. {score:.3f}"
        draw.text((x + 5, y1 + 25), label, fill="black")

    # Row 2: pixel
    y2 = title_height + row_height
    draw.text((10, y2 + 5), "Pixel similarity", fill="black")
    canvas.paste(query_thumb, (0, y2 + label_height))

    for rank, (idx, score) in enumerate(zip(pixel_indices, pixel_scores), start=1):
        x = rank * THUMB_SIZE
        img = load_thumbnail(df.iloc[idx]["local_path"], THUMB_SIZE)
        canvas.paste(img, (x, y2 + label_height))
        label = f"{rank}. {score:.3f}"
        draw.text((x + 5, y2 + 25), label, fill="black")

    output_path = OUTPUT_DIR / f"similarity_test_query_{query_index}.jpg"
    canvas.save(output_path, quality=90)
    return output_path


def print_results(df, method_name, indices, scores):
    print(f"\n{method_name} recommendations:")
    for rank, (idx, score) in enumerate(zip(indices, scores), start=1):
        title = df.iloc[idx]["title"]
        date = df.iloc[idx].get("date", "")
        print(f"{rank}. index={idx}, score={score:.3f}, title={title}, date={date}")


def main():
    df = pd.read_csv(CSV_PATH)
    colour_features = np.load(COLOUR_FEATURE_PATH)
    pixel_features = np.load(PIXEL_FEATURE_PATH)

    print(f"Loaded {len(df)} images.")
    print(f"Query index: {QUERY_INDEX}")
    print(f"Query title: {df.iloc[QUERY_INDEX]['title']}")

    colour_similarities = cosine_similarity(colour_features[QUERY_INDEX], colour_features)
    pixel_similarities = cosine_similarity(pixel_features[QUERY_INDEX], pixel_features)

    colour_indices, colour_scores = get_top_k(colour_similarities, QUERY_INDEX, TOP_K)
    pixel_indices, pixel_scores = get_top_k(pixel_similarities, QUERY_INDEX, TOP_K)

    print_results(df, "Colour-based", colour_indices, colour_scores)
    print_results(df, "Pixel-based", pixel_indices, pixel_scores)

    output_path = make_result_sheet(
        df,
        QUERY_INDEX,
        colour_indices,
        colour_scores,
        pixel_indices,
        pixel_scores,
    )

    print(f"\nSaved visual comparison to: {output_path}")


if __name__ == "__main__":
    main()