"""Fine-tune a COCO-pretrained YOLO on the defect dataset.

    python -m computer_vision.detection.train --epochs 25
"""
import argparse
import shutil

from ultralytics import YOLO

from ..common import DATA, MODELS, ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--imgsz", type=int, default=384)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--weights", default=str(MODELS / "pretrained" / "yolov8n.pt"))
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    model = YOLO(a.weights)
    run = model.train(data=str(DATA / "processed" / "detect.yaml"), epochs=a.epochs, imgsz=a.imgsz,
                      batch=a.batch, device=a.device, workers=2, project=str(ROOT / "experiments" / "runs"),
                      name="yolo", exist_ok=True, seed=0, plots=False, cache="ram", patience=8,
                      flipud=0.5, mosaic=0.5, scale=0.3, hsv_h=0, hsv_s=0, close_mosaic=5)
    MODELS.mkdir(exist_ok=True)
    shutil.copy(run.save_dir / "weights" / "best.pt", MODELS / "detector.pt")


if __name__ == "__main__":
    main()
