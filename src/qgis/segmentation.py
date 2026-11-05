import os
import argparse

import torch

import geopandas as gpd
from samgeo.detectree2 import TreeCrownDelineator

IMAGE_DIR = r"C:\Users\theel\geoxpr\data\images"

model_path = r"C:\Users\theel\geoxpr\models\230717_base.pth"
device = "cuda" if torch.cuda.is_available() else "cpu"




parser = argparse.ArgumentParser()

parser.add_argument('--filename')
parser.add_argument('--folder', choices=['france', 'gabon'])

if __name__ == "__main__":
    args = parser.parse_args()
    filename = args.filename
    folder = args.folder
    assert('.tif' in filename)

    image_path = os.path.join(IMAGE_DIR, folder, filename)
    outname = filename.replace(".tif", ".gpkg")
    output_path = os.path.join(IMAGE_DIR, folder, outname)


    deli = TreeCrownDelineator(model_path= model_path, device=device)
    geo_df = deli.predict(image_path=image_path, output_path=output_path)
