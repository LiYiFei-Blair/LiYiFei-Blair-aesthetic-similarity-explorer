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

OUTPUT_DIR = DATASET_DIR / "batch_three_method_similarity_tests"
OUTPUT_DIR.mkdir(exist_ok=True)

# 0: Allegory / figure
# 10: Winter landscape
# 20: Still life with fish
# 31: Lute player
# 41: Still life with flowers
# 59: Still Life with Flowers in a Wan-Li Vase
# 71: Battle scene
# 87: The Quacksalver
# 90: Dune landscape
# 117: Virgin and Child with St Anne
QUERY_INDICES = [0, 10, 20, 31, 41, 59, 71, 87, 90, 117]

TOP_K = 5
THUMB_SIZE = 170
LABEL_HEIGHT = 45
TITLE_HEIGHT = 75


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
    query_date = str(df.iloc[query_index].get("date", ""))
    draw.text((10, 10), f"Query index {query_index}: {query_title}", fill="black")
    draw.text((10, 32), f"Date: {query_date}", fill="black")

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


def save_summary_rows(summary_rows):
    summary_path = OUTPUT_DIR / "batch_similarity_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    return summary_path


def main():
    df = pd.read_csv(CSV_PATH)

    colour_features = np.load(COLOUR_FEATURE_PATH)
    pixel_features = np.load(PIXEL_FEATURE_PATH)
    cnn_features = np.load(CNN_FEATURE_PATH)

    feature_sets = {
        "colour": colour_features,
        "pixel": pixel_features,
        "cnn": cnn_features,
    }

    summary_rows = []

    print(f"Loaded {len(df)} images.")
    print(f"Generating comparison sheets for {len(QUERY_INDICES)} query images...")

    for query_index in QUERY_INDICES:
        if query_index >= len(df):
            print(f"Skipping invalid query index: {query_index}")
            continue

        print("\n" + "=" * 80)
        print(f"Query index: {query_index}")
        print(f"Query title: {df.iloc[query_index]['title']}")

        results = {}

        for method_name, features in feature_sets.items():
            similarities = cosine_similarity(features[query_index], features)
            indices, scores = get_top_k(similarities, query_index, TOP_K)
            results[method_name] = (indices, scores)

            print(f"\n{method_name.upper()} recommendations:")
            for rank, (idx, score) in enumerate(zip(indices, scores), start=1):
                title = df.iloc[idx]["title"]
                print(f"{rank}. index={idx}, score={score:.3f}, title={title}")

                summary_rows.append({
                    "query_index": query_index,
                    "query_title": df.iloc[query_index]["title"],
                    "method": method_name,
                    "rank": rank,
                    "recommended_index": idx,
                    "recommended_title": title,
                    "score": score,
                })

        output_path = make_result_sheet(df, query_index, results)
        print(f"\nSaved visual comparison to: {output_path}")

    summary_path = save_summary_rows(summary_rows)

    print("\nDone!")
    print(f"Saved all comparison images to: {OUTPUT_DIR}")
    print(f"Saved summary CSV to: {summary_path}")


if __name__ == "__main__":
    main()