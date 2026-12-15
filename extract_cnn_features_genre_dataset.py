from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torchvision import models, transforms


# =========================
# Settings
# =========================

DATASET_DIR = Path("rijksmuseum_dutch_paintings_genre_dataset")
CSV_PATH = DATASET_DIR / "metadata_with_basic_features.csv"

FEATURE_DIR = DATASET_DIR / "features"
FEATURE_DIR.mkdir(exist_ok=True)

CNN_FEATURE_PATH = FEATURE_DIR / "cnn_features_resnet18.npy"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================
# Image preprocessing
# =========================

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


def load_image(image_path):
    try:
        img = Image.open(image_path).convert("RGB")
        return img
    except Exception as e:
        print(f"Could not open {image_path}: {e}")
        return None


def build_feature_extractor():
    """
    Load a pre-trained ResNet18 model and remove the final classification layer.
    The output will be a 512-dimensional feature vector for each image.
    """
    print("Loading pre-trained ResNet18 model...")

    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)

    # Remove the final classification layer
    feature_extractor = nn.Sequential(*list(model.children())[:-1])
    feature_extractor.eval()
    feature_extractor.to(DEVICE)

    return feature_extractor


def extract_cnn_feature(img, model):
    img_tensor = preprocess(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        feature = model(img_tensor)

    feature = feature.squeeze().cpu().numpy()

    # Normalise feature vector
    norm = np.linalg.norm(feature)
    if norm > 0:
        feature = feature / norm

    return feature


def main():
    print(f"Using device: {DEVICE}")

    df = pd.read_csv(CSV_PATH)
    model = build_feature_extractor()

    cnn_features = []
    valid_rows = []

    print("Starting CNN feature extraction...")

    for index, row in df.iterrows():
        image_path = Path(row["local_path"])

        if not image_path.exists():
            print(f"Missing image: {image_path}")
            continue

        img = load_image(image_path)
        if img is None:
            continue

        feature = extract_cnn_feature(img, model)

        cnn_features.append(feature)
        valid_rows.append(row)

        print(f"[{len(valid_rows)}] Extracted CNN feature: {row['title'][:60]}")

    cnn_features = np.array(cnn_features)
    np.save(CNN_FEATURE_PATH, cnn_features)

    print("\nDone!")
    print(f"Valid images processed: {len(valid_rows)}")
    print(f"CNN features shape: {cnn_features.shape}")
    print(f"Saved CNN features to: {CNN_FEATURE_PATH}")


if __name__ == "__main__":
    main()