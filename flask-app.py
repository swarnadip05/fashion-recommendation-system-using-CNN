from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
import numpy as np
import pickle as pkl
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input # type: ignore
from tensorflow.keras.preprocessing import image # type: ignore
from tensorflow.keras.layers import GlobalMaxPool2D # type: ignore
from sklearn.neighbors import NearestNeighbors
import os
from numpy.linalg import norm
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from itertools import product
import re
import random

with open("filenames.pkl", "rb") as f:
    filenames = pkl.load(f)

valid_ids = set()
for name in filenames:
    match = re.search(r'(\d+)', name)
    if match:
        valid_ids.add(int(match.group(1)))
# Load styles dataset
df = pd.read_csv("styles.csv", on_bad_lines='skip')
df = df.dropna(subset=['id', 'articleType', 'gender'])
df['id'] = df['id'].astype(int)

with open("Image_features.pkl", "rb") as f:
    raw_features = pkl.load(f)
with open("filenames.pkl", "rb") as f:
    filenames = pkl.load(f)
features = {}
for path, feat in zip(filenames, raw_features):
    match = re.search(r'(\d+)', path)
    if match:
        id = int(match.group(1))
        features[id] = feat

def get_category(atype):
    atype = atype.strip().lower()
    
    if atype in ['tunic', 'tshirts', 'shirts', 'topwear', 'tops', 'sweatshirts', 'jackets', 'kurtas', 'kurtas & kurtis']:
        return 'shirt'
    elif atype in ['jeans', 'trousers', 'track pants', 'bottomwear', 'shorts', 'leggings', 'skirts', 'palazzos']:
        return 'pant'
    elif atype in ['shoes', 'sports shoes', 'casual shoes', 'sneakers', 'flats', 'heels', 'sandals', 'boots']:
        return 'shoe'
    elif atype in ['watches', 'accessories', 'bags', 'belts','sunglasses', 'jewellery', 'wristbands', 'headwear']:
        return 'accessory'
    else:
        return None

df['category'] = df['articleType'].apply(get_category)
df = df[df['category'].notnull()]
df = df[df['id'].isin(valid_ids)]
df = df.set_index('id')


def generate_outfits(fixed_id, top_k_each=5):
    if fixed_id not in df.index or fixed_id not in features:
        return []

    fixed_row = df.loc[fixed_id]
    fixed_gender = fixed_row['gender']
    fixed_cat = fixed_row['category']
    fixed_feat = features[fixed_id]

    gender_df = df[df['gender'] == fixed_gender]

    def top_k(cat):
        if cat == fixed_cat:
            return [fixed_id]
        pool = gender_df[gender_df['category'] == cat]
        pool_ids = [i for i in pool.index if i in features]
        pool_feats = [features[i] for i in pool_ids]

        if not pool_feats:
            return []
        sims = cosine_similarity([fixed_feat], pool_feats)[0]
        sorted_idx = np.argsort(sims)[::-1][:top_k_each]
        return [pool_ids[i] for i in sorted_idx]
    
    def random_k(cat, exclude_feat, top_k_each=5, similarity_threshold=0.8):
        pool = gender_df[gender_df['category'] == cat]
        pool_ids = [i for i in pool.index if i in features]
        random.shuffle(pool_ids)  # Randomize order

        selected = []
        for pid in pool_ids:
            feat = np.array(features[pid]).reshape(1, -1)
            sim = cosine_similarity(exclude_feat, feat)[0][0]
            if sim < similarity_threshold:
                selected.append(pid)
            if len(selected) == top_k_each:
                break

        return selected

    shirts = top_k('shirt')
    pants = top_k('pant')
    fixed_feat = np.array(features[fixed_id]).reshape(1, -1)
    shoes = random_k('shoe', fixed_feat)
    accs = random_k('accessory', fixed_feat)

    combos = []
    for s, p, sh, a in product(shirts, pants, shoes, accs):
        outfit = {'shirt': s, 'pant': p, 'shoe': sh, 'accessory': a}
        if fixed_id in outfit.values():
            combos.append(outfit)
        if len(combos) >= 10:
            break

    return combos

# FIXED ------------------------------------------------------------------------------------------------------------------
Image_features = pkl.load(open('Image_features.pkl', 'rb'))
filenames = pkl.load(open('filenames.pkl', 'rb'))

def extract_features_from_images(image_path, model):
    #Extracting features from images
    img=image.load_img(image_path, target_size=(224,224))
    img_array = image.img_to_array(img)
    img_expand_dim = np.expand_dims(img_array, axis=0)
    img_proprocess = preprocess_input(img_expand_dim)
    result = model.predict(img_proprocess).flatten()
    norm_result = result/norm(result)
    return norm_result

#importing ResNet50 model
model = ResNet50(weights='imagenet', include_top=False, input_shape=(224,224,3))
model.trainable = False
model = tf.keras.models.Sequential([model,
                                    GlobalMaxPool2D(),
                                    ])

neighbors = NearestNeighbors(n_neighbors=10, algorithm='brute', metric='euclidean')
neighbors.fit(Image_features)


app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/recommend', methods=['POST'])
def recommend():
    file = request.files['file']
    if not file:
        return "No file uploaded", 400
    
    filename = secure_filename(file.filename)
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)
    input_img_features = extract_features_from_images(filepath, model)
    distance, indices = neighbors.kneighbors([input_img_features])

    recommendations =  [f"static/{filenames[indices[0][0]]}",
                        f"static/{filenames[indices[0][1]]}",
                        f"static/{filenames[indices[0][2]]}",
                        f"static/{filenames[indices[0][3]]}",
                        f"static/{filenames[indices[0][4]]}",
                        f"static/{filenames[indices[0][5]]}",
                        f"static/{filenames[indices[0][6]]}",
                        f"static/{filenames[indices[0][7]]}",
                        f"static/{filenames[indices[0][8]]}",
                        f"static/{filenames[indices[0][9]]}"]
    print(recommendations)
    return render_template('recommendations.html', upload_image_url=filepath, recommendations=recommendations)

# FIXED ---------------------------------------------------------------------------------------------------------------

@app.route('/suggestions')
def suggest():
    try:
        product_id = int(request.args.get("id"))
        outfits = generate_outfits(product_id)
        return render_template("suggestions.html", outfits=outfits)
    except Exception as e:
        return f"<h3>Error generating suggestions: {e}</h3>"




if __name__ == "__main__":
    app.run(debug=True)