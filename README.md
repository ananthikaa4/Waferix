# Waferix

Defect inspection for semiconductor wafer surface images. A single upload goes
through tiled YOLOv8 detection, U-Net segmentation, a CNN second-opinion
classifier with Grad-CAM, and PatchCore anomaly detection for defect types the
supervised models were never trained on. Each defect is then measured (area,
length, orientation, optional µm calibration) and given a risk estimate. Results
are stored, browsable in a React dashboard, exportable as JSON/CSV/HTML reports,
and can be queried through a retrieval-grounded assistant.

> **Scope.** This is a research prototype. All shipped models are trained on
> procedurally generated SEM-style images, so the scores below show that the
> pipeline works end to end, not how it would perform on real fab data. The
> system never makes accept or reject decisions.

<p align="center">
  <img src="docs/screenshots/overview.jpg" alt="Waferix overview with the 3D wafer scan" width="900">
</p>

<p align="center">
  <img src="docs/pipeline.gif" alt="One image taken through tiling, detection, segmentation, anomaly scoring and measurement" width="560"><br>
  <sub>The 1536 px sample through each stage. Every frame is drawn from the engine's real outputs
  (<code>python -m docs.make_pipeline_gif</code>).</sub>
</p>

## Problem

Optical and SEM inspection produce far more images than engineers can review,
and the defects that matter are often small relative to the image. Two
difficulties shape the design:

1. **Resolution.** Downscaling a large image to a detector's input size erases
   small particles and thin scratches.
2. **Open set.** A supervised detector only knows the classes it was trained on.
   A new contamination type should be flagged, not forced into the nearest known
   class or silently ignored.

## Approach

- **Overlapping tiles** (512 px, stride 384) keep the native resolution. Boxes
  cut by a tile border are merged back per class, and segmentation and anomaly
  maps are stitched with a per-pixel maximum.
- **Supervised and unsupervised paths run side by side.** YOLOv8n and a U-Net
  find and outline the five known classes. PatchCore, fitted only on defect-free
  images, scores every patch by its distance to a memory bank of normal features.
  Anomalous regions that no detection explains are reported as `unknown_anomaly`.
- **Measurement on masks, not boxes.** Geometry comes from the U-Net mask inside
  each box. When segmentation finds nothing, the box is used and the defect is
  labelled `mask_source: bounding_box`, so the fallback is never hidden.
- **Every setting chosen on the validation split.** The confidence threshold,
  the segmenter variant and the anomaly threshold are all fixed before the test
  split is touched.

## Architecture

```mermaid
flowchart LR
    U[Dashboard / API client] -->|POST /api/inspect| A[FastAPI]
    A -->|original + display image| S[(Object storage<br/>local dir or MinIO)]
    A -->|metadata| D[(SQLite or PostgreSQL)]
    A -->|inspection id| Q{Queue<br/>thread or Celery+Redis}
    Q --> W[Worker]
    W --> E[Inference engine]
    E --> S
    W --> D
    U -->|poll status, fetch layers and reports| A
```

```mermaid
flowchart TD
    I[Grayscale image] --> P[Preprocess<br/>original by default]
    P --> T[Overlapping 512 px tiles]
    T --> Y[YOLOv8n detector]
    T --> UN[U-Net segmenter]
    T --> PC[PatchCore heatmap]
    Y --> M[Merge boxes across tiles]
    UN --> ST[Stitch masks]
    PC --> SH[Stitch heatmap]
    M --> X[Mask each box with the U-Net output]
    ST --> X
    X --> C[CNN classifier + Grad-CAM<br/>second opinion]
    SH --> K[Above-threshold regions<br/>not covered by detections]
    K --> UA[unknown_anomaly]
    C --> ME[Measurements + severity]
    UA --> ME
    ME --> R[Stored results, overlay layers, reports]
```

The default mode needs no external services: SQLite, files under `var/`, and a
single in-process worker thread. Setting `WX_QUEUE=celery`, `WX_STORAGE=minio` and
`DATABASE_URL` switches to the Docker deployment without code changes.

## Algorithms

| Stage | Method | Detail |
|---|---|---|
| Detection | YOLOv8n fine-tuned from COCO | 384 px input per tile; confidence 0.4 chosen by validation F1 |
| Segmentation | U-Net (16 base channels, 0.84 M params) | Trained on raw images with defect-centred crops to counter class imbalance; BCE, Dice, BCE+Dice and focal losses available |
| Classification | Small CNN on padded crops | Independent check on the detector's label; Grad-CAM shows the pixels it used |
| Anomaly | PatchCore (Roth et al., 2022) | Layer 2 and 4 features of the frozen YOLOv8n backbone, 3×3 local averaging, greedy k-center coreset of 4000 patches; threshold = 1.05 × max score on held-out normal images |
| Baseline | PaDiM (Defard et al., 2021) | Per-position Gaussian on 64 random channels, Mahalanobis distance |
| Measurement | OpenCV contours and moments | Area, perimeter, min-area-rect length and aspect ratio, circularity, centroid, orientation; µm values carry a 2% calibration uncertainty |
| Severity | Weighted sum, 0 to 100 | Area, category, shape and location terms; weights in `experiments/configs/severity.json` are not validated against engineering criteria |

PatchCore and PaDiM are written directly in PyTorch rather than taken from
Anomalib, so the backbone could be the same COCO-pretrained YOLOv8n already used
for detection.

## Results

Simulated test set: 100 wafers × 10 images, split 70/15/15 **by wafer** so no
wafer appears in two splits. CPU only, 2 cores. Produced by
`python -m experiments.run_experiments`; raw numbers are in
[`experiments/results/benchmarks.json`](experiments/results/benchmarks.json).

**Detection** (test split, confidence 0.4)

| Precision | Recall | mAP@50 | mAP@50:95 | False positives / image |
|---|---|---|---|---|
| 0.974 | 0.969 | 0.998 | 0.783 | 0.033 |

The COCO-pretrained model without fine-tuning finds none of the defects (F1 0.0),
so all of this comes from fine-tuning. Scratches and pattern irregularities have
the lowest recall (0.92 each). Recall is 1.00 for defects under 32 px but 0.92 for
those over 96 px, because large defects are the ones most often split by tile
borders.

| Input size | mAP@50 | mAP@50:95 |
|---|---|---|
| 256 | 0.972 | 0.691 |
| **384** | **0.998** | **0.783** |
| 512 | 0.988 | 0.772 |

| Confidence | Precision | Recall | F1 | FP / image |
|---|---|---|---|---|
| 0.25 | 0.939 | 0.990 | 0.964 | 0.087 |
| **0.40** (selected on validation) | 0.975 | 0.966 | 0.970 | 0.033 |
| 0.55 | 0.995 | 0.956 | 0.975 | 0.007 |
| 0.70 | 1.000 | 0.862 | 0.926 | 0.000 |

0.55 scores slightly higher on test than the validation-selected 0.40; the
reported operating point stays at 0.40.

**Segmentation**

| Model | Params | Dice | IoU | Latency |
|---|---|---|---|---|
| **U-Net, from scratch** (selected) | 0.84 M | 0.952 | 0.908 | 106 ms |
| U-Net, YOLOv8n encoder | 1.87 M | 0.910 | 0.835 | 75 ms |

**Preprocessing at inference** (models trained on raw images)

| Config | Test mAP@50 | Test Dice |
|---|---|---|
| original | 0.998 | 0.952 |
| Gaussian blur | 0.998 | 0.915 |
| median | 0.997 | 0.939 |
| CLAHE | 0.928 | 0.038 |
| normalised | 0.574 | 0.012 |

Contrast changes at inference move the input away from the training
distribution and break segmentation almost completely. Preprocessing is therefore
off by default and offered only for comparison.

![Preprocessing comparison](experiments/results/preprocessing_comparison.png)

**Anomaly detection** (normal vs. defective images; "unseen" = the residue-stain
and pit-cluster types never used in supervised training)

| Method | Image AUROC | Pixel AUROC | Pixel AP | AUPRO | Unseen AUROC | Latency |
|---|---|---|---|---|---|---|
| **PatchCore** | 0.986 | 0.967 | 0.259 | 0.978 | 1.000 | 182 ms |
| PaDiM | 0.979 | 0.863 | 0.153 | 0.948 | 1.000 | 33 ms |

PatchCore raised no false alarms on the normal test images. Its low pixel AP is
the honest weak point: the heatmap locates anomalies but its outlines are coarse.

<p align="center">
  <img src="docs/screenshots/unknown_anomaly.jpg" alt="Residue stain flagged as unknown anomaly" width="700"><br>
  <sub>A residue stain, a type never seen in supervised training, flagged as <code>unknown_anomaly</code>. It is reported as two regions, not one.</sub>
</p>

**Classifier:** 203 of 203 ground-truth test crops correct.

**Latency** (median, CPU)

| Component | PyTorch | ONNX Runtime |
|---|---|---|
| Detector, per tile | 34.8 ms | 25.1 ms (mAP@50 0.994) |
| Segmenter, per tile | 195.5 ms | 114.8 ms |
| Full pipeline, 512 px image | 345 ms | — |

These scores are near-perfect because simulated defects are much easier than
real ones. They validate the pipeline's plumbing and the relative comparisons,
not its absolute accuracy.

## Dashboard

| Page | Contents |
|---|---|
| Overview | 3D wafer scan, totals, anomaly rate, high-risk count, category and daily charts, pipeline replay of a recent inspection |
| Inspect | Upload or pick a sample; 3D scan view while it runs; zoomable viewer with box, mask and heatmap layers; per-defect measurements, Grad-CAM, pipeline replay, reports and assistant |
| History | Search by wafer or filename, filter by risk, delete |
| Analytics | Category and severity distributions, defect position map, recurring defect types per wafer |
| Anomalies | Heatmaps of anomalous images and unknown regions |
| Models | Versions, training curves and the benchmark tables above |

<p align="center">
  <img src="docs/screenshots/inspect.jpg" alt="Inspection view" width="440">
  <img src="docs/screenshots/models.jpg" alt="Models page" width="440">
</p>

**Visual elements.** The interface uses a beige and olive palette in a light theme, with an
olive-dark theme behind the toggle. Defect categories keep distinct earthy hues, which the
backend also uses when it draws overlays and reports.

- **3D wafer** ([`Wafer3D.jsx`](frontend/src/components/Wafer3D.jsx), Three.js). A wafer
  with a die grid, edge exclusion, notch and a thin-film sheen, scanned by an inspection head.
  It is decoration that shows the inspection idea; it does not display data. Three.js loads
  in a separate chunk after the page renders. The scene pauses when off-screen, stays still
  when the OS asks for reduced motion, and frees its WebGL context on unmount.
- **Pipeline replay** ([`PipelineReel.jsx`](frontend/src/components/PipelineReel.jsx)). A
  canvas animation that rebuilds a stored inspection stage by stage from its real image,
  mask layer, heatmap layer and boxes. The tile grid uses the same origins as
  `tiling.py`. **Save as video** records one pass to a `.webm` file with
  `MediaRecorder`.
- **Heatmaps** use the perceptually ordered *inferno* colour map instead of *jet*.

<p align="center">
  <img src="docs/screenshots/processing.jpg" alt="3D scan view while an inspection runs" width="640">
</p>

## Running it

Requires Python 3.12 or 3.13. Trained weights and the built dashboard are in the
repository, so Node 20+ is only needed to change the frontend.

```bash
./run.sh          # Linux / macOS
run.bat           # Windows
```

Open http://localhost:8000, go to **Inspect** and click a sample image. A short
walkthrough:

1. `multi_defect`: particle, scratch and crack found; select each finding to
   see its measurements and the classifier's Grad-CAM.
2. `residue_stain`: no known class fires, and PatchCore reports the region as
   an unknown anomaly.
3. `pit_cluster`: the documented failure case, an unseen type labelled as a
   crack.
4. `large_1536px`: inference over 16 overlapping tiles.
5. Download the HTML or CSV report, then check **Overview** and **Analytics**.

**Docker** (PostgreSQL, MinIO, Redis, Celery worker):

```bash
cp .env.example .env      # set the three passwords
docker compose up --build
```

There is no authentication, so the compose file binds the API to 127.0.0.1 only.

**Tests:**

```bash
pip install -r requirements-dev.txt
pytest
```

`tests/test_core.py` covers upload validation, tiling and stitching, box merging,
measurements on shapes with known geometry, severity ordering and report
escaping. `tests/test_api.py` runs full inspections through the API with the
trained models, including a 1536 px image that must be tiled.

### Retraining

```bash
python -m computer_vision.data.synthetic          # 1000 images + anomaly set
python -m computer_vision.detection.train --epochs 14
python -m computer_vision.segmentation.train --model basic --epochs 14
python -m computer_vision.segmentation.train --model pretrained --epochs 14
python -m computer_vision.classification.train
python -m computer_vision.anomaly.train
python -m experiments.run_experiments             # rewrites benchmarks.json
```

Detection training starts from the COCO weights in `models/pretrained/yolov8n.pt`.

### Real data

```bash
python -m computer_vision.data.import_dataset --images DIR --masks DIR \
    --class scratch --split train --source kolektorsdd2 --mask-suffix _GT
```

Start from an empty `datasets/processed` to avoid mixing real and simulated
images, and split by wafer or batch rather than by image. PatchCore needs
defect-free images in `datasets/processed/anomaly/train_good` and `val_good`.
MVTec AD and KolektorSDD2 carry non-commercial licence terms. WM-811K contains
wafer maps, not surface images, and does not fit this pipeline.

## API

Interactive OpenAPI docs are served at `/docs`.

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/inspect` | Multipart upload: `file`, optional `wafer_id`, `batch_id`, `equipment_id`, `pixels_per_um`, `preprocessing`. Returns `202` with an `inspection_id` |
| GET | `/api/inspect` | History; `q`, `risk`, `limit`, `offset` |
| GET | `/api/inspect/{id}` | Status, metadata and defects |
| GET | `/api/inspect/{id}/image`, `/overlay`, `/layer/mask`, `/layer/heatmap` | PNG layers for the viewer |
| GET | `/api/inspect/{id}/report.json` / `.csv` / `.html` | Reports |
| DELETE | `/api/inspect/{id}` | Remove an inspection and its stored files |
| GET | `/api/defects/{defect_id}/explanation` | Grad-CAM image |
| GET | `/api/samples`, `/api/samples/{name}`; POST `/api/samples/{name}/inspect` | Bundled sample images |
| GET | `/api/defects`, `/api/statistics`, `/api/models` | Aggregates and model metrics |
| POST | `/api/assistant` | `{"inspection_id", "question"}` |

```bash
curl -F file=@datasets/samples/multi_defect.png -F wafer_id=WAF-001 \
     -F pixels_per_um=12.5 http://localhost:8000/api/inspect
curl http://localhost:8000/api/inspect/<inspection_id>
```

Uploads are checked before decoding: format by magic bytes, an 80 MB size cap,
and, for PNG, the dimensions in the header, so a small file cannot expand into a
huge bitmap. Decoded images must be between 128 and 8192 px per side.

## Engineering assistant

The assistant answers from the inspection's own results plus TF-IDF retrieval
over `llm_assistant/knowledge/`. It works offline. Setting `WX_LLM_BASE_URL`,
`WX_LLM_MODEL` and `WX_LLM_API_KEY` sends the same retrieved context to any
OpenAI-compatible server, which then writes the answer; inspection data leaves
the machine in that case.

## Project layout

```
computer_vision/
  data/            synthetic generator, real-dataset importer
  preprocessing/   validation, denoising, CLAHE, normalisation, tiling
  detection/       YOLOv8 training and tiled inference
  segmentation/    U-Net variants, losses, evaluation
  classification/  second-opinion CNN with Grad-CAM
  anomaly/         YOLOv8n feature extractor, PatchCore, PaDiM, AUPRO
  pipeline.py      end-to-end inference engine
inspection/        measurements, severity, reports
backend/           FastAPI routes, services, SQLAlchemy models, workers
frontend/          React + Vite dashboard, Three.js wafer, pipeline replay (dist/ is the committed build)
docs/              screenshots, pipeline GIF and the script that renders it
llm_assistant/     retrieval-grounded Q&A
experiments/       severity config, benchmark script, results
datasets/          samples, manifest, annotation guidelines
models/            trained weights and selected settings
tests/
```

## Challenges

- **Tile seams.** Defects crossing a tile border appear as two partial boxes.
  Same-class boxes are merged when their intersection covers more than 45% of
  the smaller one. Large defects still lose some recall at borders (0.92).
- **One stain, several regions.** PatchCore often scores an irregular stain
  mainly on its rim, which splits it into separate hot spots. A 71 px
  morphological closing and hole filling join them before regions are counted.
- **Preprocessing mismatch.** CLAHE looked helpful visually but collapsed Dice to
  0.04, because the U-Net only saw raw intensities in training. The pipeline
  keeps preprocessing off by default.
- **Choosing a segmenter honestly.** The pretrained-encoder U-Net is faster, but
  the scratch-trained one has higher validation Dice, so it is used.

## Limitations

- Trained and evaluated on simulated images only.
- An unseen defect type that resembles a known one is classified as that type
  instead of flagged (the pit-cluster sample is reported as a crack).
- PatchCore outlines are coarse (pixel AP 0.26), and a single stain can still
  be reported as more than one region.
- Severity weights and the centre-weighted location term are placeholders, not
  derived from yield data.
- No authentication, engineer review workflow or correction feedback loop.
- No automatic retraining; model versions are recorded per release.

## Future work

- Train and evaluate on real SEM or optical data with wafer-level splits.
- Store engineer corrections and use them for active learning.
- Calibrate severity against yield or failure-analysis outcomes.
- Sharper anomaly masks (higher-resolution features, or EfficientAD).

## Licence and acknowledgements

No licence has been chosen for this repository yet. Ultralytics YOLOv8 is
AGPL-3.0, and that applies to the detector, the encoder-based U-Net and the
anomaly features, which all derive from its weights; any distribution or hosted
use must respect it.

PatchCore: K. Roth et al., *Towards Total Recall in Industrial Anomaly
Detection*, CVPR 2022. PaDiM: T. Defard et al., *PaDiM: a Patch Distribution
Modeling Framework for Anomaly Detection and Localization*, ICPR Workshops 2021.
U-Net: O. Ronneberger et al., MICCAI 2015.

Parts of this repository's documentation and tooling were prepared with help
from an AI coding assistant.
