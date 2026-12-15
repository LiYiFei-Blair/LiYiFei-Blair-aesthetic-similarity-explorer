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
CNN_FEATURE_PATH = FEATURE_DIR / "cnn_features_resnet18.npy"

OUTPUT_DIR = DATASET_DIR / "three_method_similarity_tests"
OUTPUT_DIR.mkdir(exist_ok=True)

QUERY_INDEX = 0
TOP_K = 5
THUMB_SIZE = 170
LABEL_HEIGHT = 45
TITLE_HEIGHT = 70


# =========================
# Similarity functions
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
    similarities[query_index] = -1
    top_indices = np.argsort(similarities)[::-1][:top_k]
    return top_indices, similarities[top_indices]


def load_thumbnail(image_path, size=170):
    img = Image.open(image_path).convert("RGB")
    img.thumbnail((size, size))

    canvas = Image.new("RGB", (size, size), "white")
    x = (size - img.width) // 2
    y = (size - img.height) // 2
    canvas.paste(img, (x, y))
    return canvas


def draw_method_row(canvas, draw, df, method_name, query_index, indices, scores, y):
    draw.text((10, y + 5), method_name, fill="black")

    query_thumb = load_thumbnail(df.iloc[query_index]["local_path"], THUMB_SIZE)
    canvas.paste(query_thumb, (0, y + LABEL_HEIGHT))

    draw.text((5, y + LABEL_HEIGHT + THUMB_SIZE - 18), "Query", fill="black")

    for rank, (idx, score) in enumerate(zip(indices, scores), start=1):
        x = rank * THUMB_SIZE
        img = load_thumbnail(df.iloc[idx]["local_path"], THUMB_SIZE)
        canvas.paste(img, (x, y + LABEL_HEIGHT))

        label = f"{rank}. {score:.3f}"
        draw.text((x + 5, y + 25), label, fill="black")


def make_result_sheet(df, query_index, results):
    row_height = THUMB_SIZE + LABEL_HEIGHT
    width = (TOP_K + 1) * THUMB_SIZE
    height = TITLE_HEIGHT + 3 * row_height

    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    query_title = str(df.iloc[query_index]["title"])[:100]
    draw.text((10, 10), f"Query index {query_index}: {query_title}", fill="black")

    methods = [
        ("Colour similarity", results["colour"]),
        ("Pixel similarity", results["pixel"]),
        ("CNN / ResNet18 similarity", results["cnn"]),
    ]

    for row_i, (method_name, (indices, scores)) in enumerate(methods):
        y = TITLE_HEIGHT + row_i * row_height
        draw_method_row(canvas, draw, df, method_name, query_index, indices, scores, y)

    output_path = OUTPUT_DIR / f"three_method_query_{query_index}.jpg"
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
    cnn_features = np.load(CNN_FEATURE_PATH)

    print(f"Loaded {len(df)} images.")
    print(f"Query index: {QUERY_INDEX}")
    print(f"Query title: {df.iloc[QUERY_INDEX]['title']}")

    feature_sets = {
        "colour": colour_features,
        "pixel": pixel_features,
        "cnn": cnn_features,
    }

    results = {}

    for method_name, features in feature_sets.items():
        similarities = cosine_similarity(features[QUERY_INDEX], features)
        indices, scores = get_top_k(similarities, QUERY_INDEX, TOP_K)
        results[method_name] = (indices, scores)

    print_results(df, "Colour-based", *results["colour"])
    print_results(df, "Pixel-based", *results["pixel"])
    print_results(df, "CNN / ResNet18-based", *results["cnn"])

    output_path = make_result_sheet(df, QUERY_INDEX, results)

    print(f"\nSaved three-method visual comparison to: {output_path}")


if __name__ == "__main__":
    main()