from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

DATASET_DIR = Path("rijksmuseum_dutch_paintings_genre_dataset")
IMAGE_DIR = DATASET_DIR / "images"
CSV_PATH = DATASET_DIR / "rijksmuseum_metadata.csv"
OUTPUT_PATH = DATASET_DIR / "dataset_preview.jpg"

THUMB_SIZE = 160
GRID_COLS = 8
MAX_IMAGES = 64


def load_image(path):
    try:
        img = Image.open(path).convert("RGB")
        img.thumbnail((THUMB_SIZE, THUMB_SIZE))
        return img
    except Exception as e:
        print(f"Could not open {path}: {e}")
        return None


def main():
    df = pd.read_csv(CSV_PATH)
    df = df.head(MAX_IMAGES)

    rows = (len(df) + GRID_COLS - 1) // GRID_COLS
    canvas_width = GRID_COLS * THUMB_SIZE
    canvas_height = rows * THUMB_SIZE

    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")

    valid_count = 0

    for i, row in df.iterrows():
        image_path = Path(row["local_path"])

        if not image_path.exists():
            print(f"Missing image: {image_path}")
            continue

        img = load_image(image_path)
        if img is None:
            continue

        col = valid_count % GRID_COLS
        row_index = valid_count // GRID_COLS

        x = col * THUMB_SIZE + (THUMB_SIZE - img.width) // 2
        y = row_index * THUMB_SIZE + (THUMB_SIZE - img.height) // 2

        canvas.paste(img, (x, y))
        valid_count += 1

    canvas.save(OUTPUT_PATH, quality=90)

    print("Dataset preview created!")
    print(f"Valid images shown: {valid_count}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()