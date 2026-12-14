# Fashion Recommendation System using CNN (ResNet50)

Flask web application and notebook for content-based fashion image similarity search and outfit recommendations using ResNet50 feature embeddings and Nearest Neighbors.

## Setup & Build

1. Create and activate a Python 3.11 virtual environment:
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Build feature pickles (`Image_features.pkl` and `filenames.pkl`) from `static/images/` (generates a small sample dataset from `styles.csv` if `static/images/` has fewer than 10 images):
   ```powershell
   python build_features.py
   ```
4. Run the Flask server:
   ```powershell
   python flask-app.py
   ```
   Open `http://127.0.0.1:5000` in your browser.

## Attribution

Copied and built from [archis-kodes/fashion-recommendation-system-using-CNN](https://github.com/archis-kodes/fashion-recommendation-system-using-CNN).
