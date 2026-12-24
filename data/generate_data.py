import pandas as pd
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

# 1. Définition des chemins
DATA_DIR = Path(__file__).resolve().parent

ZIP_PATH = DATA_DIR / "ai4i.zip"
CSV_PATH = DATA_DIR / "ai4i2020.csv"

# 2. URL officielle du dataset
DATA_URL = (
    "https://archive.ics.uci.edu/static/public/"
    "601/ai4i+2020+predictive+maintenance+dataset.zip"
)

# 3. Téléchargement du dataset
print("Téléchargement du dataset...")

urlretrieve(DATA_URL, ZIP_PATH)

# 4. Extraction du fichier CSV
with ZipFile(ZIP_PATH, "r") as zip_file:
    zip_file.extract("ai4i2020.csv", DATA_DIR)

# 5. Suppression du fichier ZIP
ZIP_PATH.unlink()

# 6. Chargement du dataset
df = pd.read_csv(CSV_PATH)

# 7. Vérification du dataset
print("-" * 50)
print("Dataset téléchargé avec succès !")
print("-" * 50)

print("Dimensions :", df.shape)

print("\nColonnes :")
print(df.columns.tolist())

print("\nAperçu du dataset :")
print(df.head())

print("\nRépartition des classes :")
print(df["Machine failure"].value_counts())

print("\nTaux de panne :")
print(f"{df['Machine failure'].mean():.2%}")

print("\nFichier sauvegardé :", CSV_PATH)