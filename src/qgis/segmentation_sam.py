import os 
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import argparse
import webbrowser

import matplotlib.pyplot as plt
from IPython.display import display

import leafmap
import rasterio

from samgeo import SamGeo
from samgeo.common import tms_to_geotiff

import torch
import torch_directml

device = "cpu"
print(f"Using DirectML Device: {device}")

IMAGE_DIR = r"C:\Users\theel\geoxpr\data\images"

parser = argparse.ArgumentParser()
parser.add_argument("--filename")
parser.add_argument("--folder", choices=["gabon", "france"])


if __name__ == "__main__":
    args = parser.parse_args()
    filename = args.filename
    folder = args.folder 

    os.chdir(os.path.join(IMAGE_DIR, folder))

    assert(".tif" in filename)

    image_path = os.path.join(IMAGE_DIR, folder, filename)
    dataset = rasterio.open(image_path)
    
    print("Forme du raster :", dataset.count, dataset.width, dataset.height)
    
    #print(f"0 : {dataset.bounds[0]}, 1 : {dataset.bounds[1]}, 2 : {dataset.bounds[2]}, 3 : {dataset.bounds[3]}")

    xmin = dataset.bounds[0]
    ymin = dataset.bounds[1]
    xmax = dataset.bounds[2]
    ymax = dataset.bounds[3]
    
    longitude = (xmax + xmin) / 2
    latitude = (ymax + ymin) / 2

    print(f"long : {longitude}, lat : {latitude}")

    m = leafmap.Map(center=[longitude, latitude], zoom=15, height="800px")
    m.add_basemap("SATELLITE")
    m.add_raster(image_path, layer_name="Image Satellite")

    bbox = [xmin, ymin, xmax, ymax]

    #if its needed to print the non-segmented image
    # m.to_html("map.html")
    # webbrowser.open("map.html")

    sam_kwargs = {
        "points_per_side": 16, #increase the density of the elements to be segmented -> we have more details but the calculation time increases
        "crop_n_layers": 1, #cropping of the image, helps detecting small objects, here might not be useful since the forst is super dense but worth the try
        "pred_iou_thresh": 0.88, #lowering the expectation for precision to keep the borders that are uncertain
        "stability_score_thresh": 0.92, #same
    }


    sam = SamGeo(
        model_type="vit_b",
        device=device,
        sam_kwargs=sam_kwargs,

    )

    print(sam.mask_generator is not None)

    mask = "segment_final.tif"
    sam.generate(
        image_path,
        mask, 
        batch=True, 
        batch_sample_size=(1024, 1024), 
        foreground=True, 
        erosion_kernel=(3, 3), 
        mask_multiplier=255,
    )

    vector = "segment_final.gpkg"
    sam.tiff_to_gpkg(mask, vector, simplify_tolerance=None)

    shapefile = "segment_final.shp"
    sam.tiff_to_vector(mask, shapefile)

    style = {
        "color": "#3388ff",
        "weight": 2,
        "fillColor": "#7c4185",
        "fillOpacity": 0.5,
    }

    m.add_vector(vector, layer_name="Vector", style=style)
    m.to_html("map.html")
    webbrowser.open("map.html")
    