# WaferVision AI

Semiconductor wafer defect inspection: tiled YOLO detection, U-Net segmentation,
PatchCore anomaly detection, defect measurement, reports and a React dashboard.

> Educational prototype. The shipped models are trained on **simulated** images, so
> their scores say nothing about real SEM or optical data. The system makes no
> wafer accept or reject decisions.

## Quick start

Needs Python 3.12 or 3.13. Trained models and the built dashboard are included, so
Node 20+ is only needed if you change the frontend.

    run.bat        # Windows
    ./run.sh       # Linux / macOS

Then open http://localhost:8000. On the **Inspect** page, click a sample image or
upload your own. This mode uses SQLite, local file storage and an in-process worker.

### Docker (PostgreSQL, MinIO, Redis, Celery)

    cp .env.example .env     # then fill in the three values
    docker compose up --build

The app has no login, so the compose file publishes it on 127.0.0.1 only.

## Dashboard

| Page | What it does |
|---|---|
| Overview | Totals, anomaly rate, high-risk count, category and daily charts |
| Inspect | Drag-and-drop or sample upload; zoomable viewer with box, mask and heatmap layers; filters; Grad-CAM; reports; assistant |
| History | Search, filter by risk, delete |
| Analytics | Category and severity distribution, defect position map, recurring patterns |
| Anomalies | Heatmaps of anomalous images and unknown regions |
| Models | Versions, training curves, every benchmark table |

## Measured results (simulated test set, 2 CPU cores)

| Component | Result |
|---|---|
| Detector | mAP@50 0.998, mAP@50:95 0.783, precision 0.974, recall 0.969 |
| U-Net (basic, selected) | Dice 0.952, IoU 0.908 |
| U-Net (pretrained encoder) | Dice 0.910, IoU 0.835 |
| Defect classifier | 100% on 203 ground-truth crops |
| PatchCore | image AUROC 0.986, AUPRO 0.978, pixel AP 0.26 |
| PaDiM | image AUROC 0.979, AUPRO 0.948, pixel AP 0.15 |
| Full pipeline | about 0.35 s per 512 px image |

These are near-perfect because simulated defects are far easier than real ones.
Known weak points: low pixel AP means unknown-anomaly outlines are coarse and one
stain can still be reported as more than one region; an unseen defect type can be mistaken
for a known one (the pit-cluster sample is reported as a crack); CLAHE or
normalization at inference breaks segmentation because training used raw images.

## Retraining

    python -m computer_vision.data.synthetic          # 1000 images + anomaly set
    python -m computer_vision.detection.train --epochs 14
    python -m computer_vision.segmentation.train --model basic --epochs 14
    python -m computer_vision.segmentation.train --model pretrained --epochs 14
    python -m computer_vision.classification.train
    python -m computer_vision.anomaly.train
    python -m experiments.run_experiments
    pytest

Detection training needs the COCO weights at `models/pretrained/yolov8n.pt`
(included). Segmentation also supports `--loss bce|dice|bce_dice|focal`.

### Using real data

    python -m computer_vision.data.import_dataset --images DIR --masks DIR \
        --class scratch --split train --source kolektorsdd2 --mask-suffix _GT

Start from an empty `datasets/processed` if you do not want to mix real and
simulated images, and split by wafer or batch, not by image. For PatchCore, put
defect-free images in `datasets/processed/anomaly/train_good` and `val_good`.
MVTec AD and KolektorSDD2 have non-commercial licence terms; read them first.
WM-811K holds wafer maps, not surface images, and is not used here.

## API

| Method | Path |
|---|---|
| POST | /api/inspect (multipart: file, wafer_id, batch_id, equipment_id, pixels_per_um, preprocessing) |
| GET | /api/inspect, /api/inspect/{id}, /image, /overlay, /layer/mask, /layer/heatmap |
| GET | /api/inspect/{id}/report.json, .csv, .html |
| DELETE | /api/inspect/{id} |
| GET | /api/defects, /api/statistics, /api/models |
| POST | /api/assistant |

Interactive docs are at `/docs`.

## Engineering assistant

By default it answers offline from the inspection results and
`llm_assistant/knowledge/`. To have a language model write the answers, point it
at any OpenAI-compatible server with `WV_LLM_BASE_URL`, `WV_LLM_MODEL` and
`WV_LLM_API_KEY`. Inspection data is then sent to that server.

## Scope and differences from the specification

- **No human-in-the-loop.** FR14, engineer review controls, correction storage,
  review status and the Users table are left out. Nothing checks a prediction
  unless a person chooses to, and unknown anomalies are only flagged.
- PatchCore and PaDiM are implemented directly in PyTorch using the COCO-pretrained
  YOLOv8n backbone, not through Anomalib with ImageNet weights.
- EfficientAD, Attention U-Net, SHAP and a YOLO model-size comparison were not run.
- Explanations: Grad-CAM applies to the second-opinion CNN classifier, not to YOLO.
- Severity weights (`experiments/configs/severity.json`) are placeholders.
- Model training history is per run; there is no automatic retraining or deployment.

## Layout

    computer_vision/   data, preprocessing, detection, segmentation, classification, anomaly
    inspection/        measurements, severity, reports
    backend/           FastAPI routes, services, database, workers
    frontend/          React dashboard
    llm_assistant/     grounded question answering
    experiments/       configs, benchmark script, results
    models/            trained weights
    tests/

## Licences

Ultralytics YOLO (and weights derived from it, including the detector, the
pretrained U-Net and the anomaly features) is AGPL-3.0. That matters if you
distribute the project or offer it as a service.
