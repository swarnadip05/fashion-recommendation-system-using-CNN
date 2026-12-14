"""Build ResNet50 feature pickles (Image_features.pkl, filenames.pkl) from static/images.

If static/images does not yet contain at least 10 product images, generates a small
diverse sample image set from styles.csv so the Flask app can run out of the box.
"""

import os
import pickle as pkl
import random

import numpy as np
import pandas as pd
from numpy.linalg import norm
from PIL import Image, ImageDraw
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input  # type: ignore
from tensorflow.keras.layers import GlobalMaxPool2D  # type: ignore
from tensorflow.keras.preprocessing import image as keras_image  # type: ignore

IMAGES_DIR = os.path.join("static", "images")
SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def get_category(atype: str):
    """Map styles.csv articleType to outfit category matching flask-app.py."""
    atype = str(atype).strip().lower()
    if atype in [
        "tunic", "tshirts", "shirts", "topwear", "tops",
        "sweatshirts", "jackets", "kurtas", "kurtas & kurtis",
    ]:
        return "shirt"
    if atype in [
        "jeans", "trousers", "track pants", "bottomwear",
        "shorts", "leggings", "skirts", "palazzos",
    ]:
        return "pant"
    if atype in [
        "shoes", "sports shoes", "casual shoes", "sneakers",
        "flats", "heels", "sandals", "boots",
    ]:
        return "shoe"
    if atype in [
        "watches", "accessories", "bags", "belts",
        "sunglasses", "jewellery", "wristbands", "headwear",
    ]:
        return "accessory"
    return None


def _draw_sample_product(filepath: str, category: str, seed: int) -> None:
    """Create a visually distinct synthetic product image for sample testing."""
    rng = random.Random(seed)
    bg = (rng.randint(20, 240), rng.randint(20, 240), rng.randint(20, 240))
    fg = (rng.randint(20, 240), rng.randint(20, 240), rng.randint(20, 240))
    accent = (rng.randint(20, 240), rng.randint(20, 240), rng.randint(20, 240))

    img = Image.new("RGB", (224, 224), bg)
    draw = ImageDraw.Draw(img)

    # Category-inspired silhouette + unique geometric texture so embeddings vary well
    if category == "shirt":
        draw.rectangle([52, 48, 172, 186], fill=fg, outline=accent, width=4)
        draw.polygon([(52, 48), (20, 92), (46, 110), (52, 88)], fill=fg)
        draw.polygon([(172, 48), (204, 92), (178, 110), (172, 88)], fill=fg)
    elif category == "pant":
        draw.rectangle([58, 36, 166, 95], fill=fg, outline=accent, width=3)
        draw.rectangle([58, 95, 106, 200], fill=fg, outline=accent, width=3)
        draw.rectangle([118, 95, 166, 200], fill=fg, outline=accent, width=3)
    elif category == "shoe":
        draw.ellipse([30, 115, 194, 175], fill=fg, outline=accent, width=4)
        draw.rectangle([45, 75, 120, 140], fill=accent)
    else:
        draw.ellipse([48, 48, 176, 176], fill=fg, outline=accent, width=6)
        draw.ellipse([80, 80, 144, 144], fill=bg)

    # Add deterministic random stripes/dots for distinct CNN activations
    for _ in range(rng.randint(3, 8)):
        x0, y0 = rng.randint(0, 180), rng.randint(0, 180)
        x1, y1 = x0 + rng.randint(15, 60), y0 + rng.randint(15, 60)
        color = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
        if rng.random() < 0.5:
            draw.line([x0, y0, x1, y1], fill=color, width=rng.randint(2, 6))
        else:
            draw.ellipse([x0, y0, x1, y1], outline=color, width=3)

    img.save(filepath, format="JPEG", quality=90)


def ensure_sample_images(styles_csv: str = "styles.csv", per_group: int = 3) -> None:
    """Populate static/images with sample images from styles.csv if fewer than 10 exist."""
    os.makedirs(IMAGES_DIR, exist_ok=True)
    existing = [f for f in os.listdir(IMAGES_DIR) if f.lower().endswith(SUPPORTED_EXTS)]
    if len(existing) >= 10:
        print(f"Found {len(existing)} images in {IMAGES_DIR}; skipping sample generation.")
        return

    df = pd.read_csv(styles_csv, on_bad_lines="skip")
    df = df.dropna(subset=["id", "articleType", "gender"])
    df["id"] = df["id"].astype(int)
    df["category"] = df["articleType"].apply(get_category)
    df = df[df["category"].notnull()]

    created = 0
    for gender in ["Men", "Women"]:
        for cat in ["shirt", "pant", "shoe", "accessory"]:
            subset = df[(df["gender"] == gender) & (df["category"] == cat)]
            for pid in subset["id"].head(per_group):
                out_path = os.path.join(IMAGES_DIR, f"{int(pid)}.jpg")
                if not os.path.exists(out_path):
                    _draw_sample_product(out_path, cat, seed=int(pid))
                    created += 1

    print(f"Generated {created} sample product images in {IMAGES_DIR}.")


def build_feature_pickles() -> None:
    """Extract ResNet50 embeddings for all images in static/images and save pickles."""
    image_files = sorted(
        f for f in os.listdir(IMAGES_DIR) if f.lower().endswith(SUPPORTED_EXTS)
    )
    if len(image_files) < 10:
        raise RuntimeError(
            f"Need at least 10 images in {IMAGES_DIR} for k=10 NearestNeighbors, found {len(image_files)}."
        )

    base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False
    model = tf.keras.models.Sequential([base_model, GlobalMaxPool2D()])

    filenames = []
    features = []
    for fname in image_files:
        full_path = os.path.join(IMAGES_DIR, fname)
        img = keras_image.load_img(full_path, target_size=(224, 224))
        arr = keras_image.img_to_array(img)
        arr = np.expand_dims(arr, axis=0)
        arr = preprocess_input(arr)
        feat = model.predict(arr, verbose=0).flatten()
        feat = feat / norm(feat)

        filenames.append(f"images/{fname}")
        features.append(feat)

    with open("Image_features.pkl", "wb") as f:
        pkl.dump(features, f)
    with open("filenames.pkl", "wb") as f:
        pkl.dump(filenames, f)

    print(f"Saved {len(filenames)} feature vectors to Image_features.pkl and filenames.pkl.")


if __name__ == "__main__":
    ensure_sample_images()
    build_feature_pickles()
