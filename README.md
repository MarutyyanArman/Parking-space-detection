# Parking Space Detection from Aerial Orthophotos

Semantic segmentation of parking spaces in high-resolution aerial imagery, developed during a
computer-vision internship at the *Direction des Systemes d'Information* (DSI) of the City of
Marseille. The system detects parking areas in aerial orthophotos and exports the results as
geo-referenced masks that overlay the source imagery in a GIS (QGIS).

Each pixel is classified into one of three classes:

| Class | Label | Colour in output |
|:-----:|-------|------------------|
| 0 | Non-parking (background) | transparent |
| 1 | Empty parking | green |
| 2 | Occupied parking | red |

The notebook trains and compares **three architectures** under identical conditions and keeps
the one with the best validation mean IoU:

| Approach | Architecture | Encoder |
|----------|--------------|---------|
| 1 | U-Net | ResNet-34 (ImageNet) |
| 2 | U-Net | EfficientNet-B3 (ImageNet) |
| 3 | SegFormer | MiT-B3 (ImageNet) |

---

## Pipeline

The project is a full geospatial pipeline, from raw orthophoto to usable GIS layer:

1. **Data preparation (QGIS).** A 5 cm/pixel orthophoto of a Marseille urban zone is annotated
   by drawing polygons over parking spaces, then rasterised (vector to raster) into class masks.
2. **Tiling.** Imagery and masks are cut into aligned 512x512 tiles.
3. **Cleaning.** Tiles with no relevant parking pixels are removed, and every image tile is
   checked for an exactly matching mask tile, giving a synchronised dataset.
4. **Spatial filtering (COSIA).** Before inference, the French COSIA land-cover layer is used in
   QGIS to keep only surfaces where parking can physically exist (accessible impervious areas),
   excluding roofs, water and vegetation. This reduces false positives and speeds up prediction.
5. **Training.** Three architectures are trained with a combined Cross-Entropy + Dice loss,
   class weighting to counter background dominance, AdamW, a cosine learning-rate schedule and
   mixed precision. The best model by validation mean IoU is kept.
6. **Inference.** The best model predicts on unseen tiles and writes single-band `uint8`
   GeoTIFF masks with an embedded colormap, preserving the CRS and transform of each input tile.

---

## Results

### Spatial filtering with COSIA

A binary road/impervious mask (left) is derived from the COSIA land-cover layer (right) and used
to restrict inference to plausible parking areas.

![COSIA spatial filtering](assets/cosia_spatial_filter.jpg)

### Example detection

On-street parking detected and overlaid on the orthophoto.

![Street parking detection](assets/result_street_parking.jpg)

### A known limitation

Moving vehicles on wide roads are sometimes misclassified as occupied parking. The input crop
(left) and the prediction (right) show a car in traffic being picked up as a parked vehicle.

Input | Prediction
:---:|:---:
![input](assets/limitation_input.jpg) | ![prediction](assets/limitation_prediction.jpg)

---

## What worked and what did not

**Strengths.** The pipeline is fully automatic from raw imagery to segmented masks; COSIA
pre-filtering cuts the search space to plausible areas; and the saved weights generalise to new
zones without retraining.

**Limitations.** The training dataset is limited, which caps generalisation; vehicles in motion
can be read as occupied spaces; large lots are sometimes under-segmented; and dense built-up
areas or strong shadows can cause misclassification. Larger and more varied annotations, harder
negative examples, and stronger post-processing would address most of these.

---

## Repository structure

```
parking-space-detection/
├── notebooks/
│   └── parking_segmentation.ipynb   # training (3 approaches) + geo-referenced inference
├── assets/                          # result figures used in this README
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Setup

```bash
git clone https://github.com/<your-username>/parking-space-detection.git
cd parking-space-detection

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install torch torchvision    # match your platform: https://pytorch.org
pip install -r requirements.txt
```

Open `notebooks/parking_segmentation.ipynb`, set the dataset paths in the Configuration cell,
and run the cells in order. To run inference only with pre-trained weights, set
`PREDICT_ONLY = True` and point `PRETRAINED_CKPT` at the `.pth` file (see the guide at the top
of the notebook).

---

## Data availability

The aerial orthophotos, the hand-labelled masks and the trained weights were produced during
the internship and belong to the City of Marseille DSI. They are **not** included in this
repository. The figures above are provided only to illustrate the pipeline and model behaviour.
To reproduce the pipeline, supply your own paired 512x512 GeoTIFF tiles and masks.

Source data references: 2022 orthophoto (Metropole Aix-Marseille-Provence) and the COSIA
land-cover dataset (data.gouv.fr).

---

## Tech stack

Python, PyTorch, segmentation-models-pytorch, Albumentations, Rasterio, OpenCV, NumPy,
scikit-learn, Matplotlib, QGIS.

## License

Code released under the [MIT License](LICENSE). The dataset, the trained weights and the formal
project report are not covered by this license and are not distributed.
