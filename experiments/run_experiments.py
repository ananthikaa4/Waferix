"""Run every benchmark and write experiments/results/benchmarks.json.

    python -m experiments.run_experiments

Settings (segmenter, confidence threshold) are chosen on the validation split.
Reported scores come from the held-out test split.
"""
import csv
import json
import os
import platform
import shutil
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from computer_vision.anomaly import evaluate as anomaly_eval
from computer_vision.anomaly.patchcore import PaDiM, PatchCore
from computer_vision.classification.model import DefectCNN
from computer_vision.classification.train import crops
from computer_vision.common import CLASSES, DATA, MODELS, RESULTS, ROOT
from computer_vision.preprocessing.normalization import normalize
from computer_vision.preprocessing.pipeline import CONFIGS, preprocess
from computer_vision.segmentation import evaluate as seg_eval
from computer_vision.segmentation.train import load as load_seg

TMP = ROOT / "experiments" / "runs"
PROC = DATA / "processed"


def val(model, split="test", imgsz=384, data=PROC / "detect.yaml"):
    m = model.val(data=str(data), split="val" if split == "validation" else split, imgsz=imgsz, device="cpu",
                  workers=2, batch=1 if str(model.model).endswith(".onnx") else 16, plots=False,
                  verbose=False, project=str(TMP), name="val", exist_ok=True)
    return dict(precision=float(m.box.mp), recall=float(m.box.mr), map50=float(m.box.map50),
                map50_95=float(m.box.map)), m


def ground_truth(label, size=512):
    out = []
    for line in label.read_text().splitlines():
        c, x, y, w, h = (float(v) for v in line.split())
        out.append((int(c), [(x - w / 2) * size, (y - h / 2) * size, (x + w / 2) * size, (y + h / 2) * size]))
    return out


def iou(a, b):
    inter = max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / max(area(a) + area(b) - inter, 1e-9)


def predictions(model, split, imgsz=384):
    paths = sorted((PROC / split / "images").glob("*.png"))
    out = []
    for p in paths:
        r = model.predict(str(p), imgsz=imgsz, conf=0.05, device="cpu", verbose=False)[0]
        preds = list(zip(r.boxes.cls.int().tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist()))
        out.append((ground_truth(PROC / split / "labels" / f"{p.stem}.txt"), preds))
    return out


def match(data, conf, class_agnostic=False):
    """Greedy IoU>=0.5 matching. Returns (metrics, [(gt box, found)])."""
    tp = fp = fn = 0
    hits = []
    for gts, preds in data:
        used = set()
        for c, box, s in sorted(preds, key=lambda p: -p[2]):
            if s < conf:
                continue
            cands = [(iou(box, g), i) for i, (gc, g) in enumerate(gts)
                     if i not in used and (class_agnostic or gc == c)]
            best = max(cands, default=(0, None))
            if best[0] >= 0.5:
                used.add(best[1])
                tp += 1
            else:
                fp += 1
        fn += len(gts) - len(used)
        hits += [(g, i in used) for i, (_, g) in enumerate(gts)]
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-9), false_positives_per_image=fp / len(data)), hits


def preprocessing_data(name, split):
    """Copy a split through one preprocessing config and return its data yaml."""
    root = TMP / f"prep_{name}_{split}"
    for sub in ("images", "labels"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    for p in (PROC / split / "images").glob("*.png"):
        cv2.imwrite(str(root / "images" / p.name), preprocess(cv2.imread(str(p), 0), name))
        shutil.copy(PROC / split / "labels" / f"{p.stem}.txt", root / "labels")
    y = root / "data.yaml"
    y.write_text(json.dumps({"path": str(root), "train": "images", "val": "images",
                             "names": dict(enumerate(CLASSES))}))
    return y


def timed(fn, n=20):
    fn()
    times = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))


def detection(bench):
    model = YOLO(str(MODELS / "detector.pt"))
    test, m = val(model)
    names = [model.names[i] for i in m.box.ap_class_index]
    d = bench["detection"] = dict(test=test)
    d["per_class"] = [dict(category=n, precision=float(m.box.p[i]), recall=float(m.box.r[i]),
                           map50=float(m.box.ap50[i])) for i, n in enumerate(names)]
    print("E2 resolution", flush=True)
    d["resolution"] = [dict(image_size=s, **val(model, imgsz=s)[0]) for s in (256, 384, 512)]

    print("E3 confidence", flush=True)
    vp, tp = predictions(model, "validation"), predictions(model, "test")
    thresholds = (0.1, 0.25, 0.4, 0.55, 0.7)
    chosen = max(thresholds, key=lambda t: match(vp, t)[0]["f1"])
    (MODELS / "detector_conf.txt").write_text(str(chosen))
    d["confidence"] = [dict(threshold=t, **match(tp, t)[0], selected=("yes" if t == chosen else "")) for t in thresholds]
    d["test"]["false_positives_per_image"] = match(tp, chosen)[0]["false_positives_per_image"]

    print("E5 small defects", flush=True)
    small = []
    for size in (384, 512):
        _, hits = match(tp if size == 384 else predictions(model, "test", size), chosen)
        for label, lo, hi in (("small (<32 px)", 0, 32), ("medium (32-96 px)", 32, 96), ("large (>96 px)", 96, 1e9)):
            sel = [f for g, f in hits if lo <= max(g[2] - g[0], g[3] - g[1]) < hi]
            if sel:
                small.append(dict(image_size=size, defect_size=label, count=len(sel), recall=float(np.mean(sel))))
    d["small_defects"] = small

    print("E1 pretrained vs fine-tuned", flush=True)
    base = predictions(YOLO(str(MODELS / "pretrained" / "yolov8n.pt")), "test")
    d["pretrained_vs_finetuned"] = [
        dict(model="COCO pretrained (class ignored)", **match(base, 0.25, class_agnostic=True)[0]),
        dict(model="fine-tuned", **match(tp, chosen)[0])]
    return model


def preprocessing(bench, model):
    print("E4 preprocessing", flush=True)
    seg = seg_eval.load_model(MODELS / (MODELS / "segmenter.txt").read_text())
    imgs, masks = load_seg("test")
    rows = []
    for name in CONFIGS:
        rows.append(dict(
            config=name,
            val_map50=val(model, "val", data=preprocessing_data(name, "validation"))[0]["map50"],
            test_map50=val(model, "val", data=preprocessing_data(name, "test"))[0]["map50"],
            test_dice=seg_eval.evaluate(seg, [preprocess(i, name) for i in imgs], masks)["dice"]))
    bench["preprocessing"] = rows


def segmentation(bench):
    print("segmentation", flush=True)
    vi, vm = load_seg("validation")
    ti, tm = load_seg("test")
    rows, scores = [], {}
    for kind in ("basic", "pretrained"):
        path = MODELS / f"unet_{kind}.pt"
        if not path.exists():
            continue
        model = seg_eval.load_model(path)
        scores[kind] = seg_eval.evaluate(model, vi, vm)["dice"]
        rows.append(dict(model=f"U-Net ({kind})", val_dice=scores[kind], **seg_eval.evaluate(model, ti, tm),
                         parameters=sum(p.numel() for p in model.parameters()),
                         latency_ms=timed(lambda: seg_eval.predict(model, ti[0]), 10)))
    best = max(scores, key=scores.get)
    (MODELS / "segmenter.txt").write_text(f"unet_{best}.pt")
    selected = next(r for r in rows if best in r["model"])
    bench["segmentation"] = dict(comparison=rows, selected=selected)


def classification(bench):
    model = DefectCNN()
    model.load_state_dict(torch.load(MODELS / "classifier.pt", weights_only=True))
    model.eval()
    x, y = crops("test")
    with torch.inference_mode():
        pred = model(torch.from_numpy(normalize(x))[:, None]).argmax(1).numpy()
    bench["classification"] = dict(test_accuracy=float((pred == y).mean()), crops=len(y))


def anomaly(bench):
    print("anomaly", flush=True)
    train = [i for i, _ in anomaly_eval.load("train_good")]
    good, known, unseen = (anomaly_eval.load(g) for g in ("test_good", "test_known", "test_unseen"))
    out = {}
    ck = torch.load(MODELS / "patchcore.pt", weights_only=True)
    padim = PaDiM()
    padim.fit(train)
    for name, model in (("patchcore", PatchCore(ck["bank"], ck["size"])), ("padim", padim)):
        r = anomaly_eval.evaluate(model, good, known + unseen)
        u = anomaly_eval.evaluate(model, good, unseen)
        r["unseen_image_auroc"], r["unseen_aupro"] = u["image_auroc"], u["aupro"]
        r["latency_ms"] = timed(lambda: model.heatmap(good[0][0]), 10)
        out[name] = r
    pc = PatchCore(ck["bank"], ck["size"])
    flag = lambda s: float(np.mean([anomaly_eval.image_score(pc.heatmap(i)) > ck["threshold"] for i, _ in s]))
    out["patchcore"].update(false_alarm_rate=flag(good), unseen_detection_rate=flag(unseen))
    bench["anomaly"] = out


def latency(bench, model):
    print("E6 ONNX and latency", flush=True)
    import onnxruntime as ort
    img = cv2.imread(str(sorted((PROC / "test" / "images").glob("*.png"))[0]))
    onnx_path = model.export(format="onnx", imgsz=384, simplify=False)
    onnx_model = YOLO(str(onnx_path), task="detect")
    rows = []
    for name, m in (("PyTorch", model), ("ONNX Runtime", onnx_model)):
        ms = timed(lambda: m.predict(img, imgsz=384, device="cpu", verbose=False))
        rows.append(dict(component="detector", runtime=name, latency_ms=ms, images_per_second=1000 / ms,
                         map50=val(m)[0]["map50"]))
    seg = seg_eval.load_model(MODELS / (MODELS / "segmenter.txt").read_text())
    x = torch.zeros(1, 1, 512, 512)
    path = MODELS / "segmenter.onnx"
    torch.onnx.export(seg, x, str(path), input_names=["x"], output_names=["y"], dynamo=False)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for name, fn in (("PyTorch", lambda: seg(x)), ("ONNX Runtime", lambda: sess.run(None, {"x": x.numpy()}))):
        with torch.inference_mode():
            ms = timed(fn, 10)
        rows.append(dict(component="segmenter", runtime=name, latency_ms=ms, images_per_second=1000 / ms, map50=None))
    from computer_vision.pipeline import Engine
    engine = Engine()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ms = timed(lambda: engine.inspect(gray), 10)
    rows.append(dict(component="full pipeline (512 px)", runtime="PyTorch", latency_ms=ms,
                     images_per_second=1000 / ms, map50=None))
    bench["latency"] = rows


def detector_history():
    path = TMP / "yolo" / "results.csv"
    if not path.exists():
        return
    with open(path) as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    hist = [dict(epoch=int(r["epoch"]), map50=float(r["metrics/mAP50(B)"]),
                 map50_95=float(r["metrics/mAP50-95(B)"])) for r in rows]
    (RESULTS / "history_detector.json").write_text(json.dumps(hist, indent=1))


def log_mlflow(bench):
    try:
        os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'experiments' / 'mlflow.db'}")
        os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
        import mlflow
    except ImportError:
        print("mlflow not installed; skipping experiment tracking")
        return
    mlflow.set_experiment("wafervision")
    runs = {"detector": bench["detection"]["test"], "segmenter": bench["segmentation"]["selected"],
            "classifier": bench["classification"], "patchcore": bench["anomaly"]["patchcore"],
            "padim": bench["anomaly"]["padim"]}
    for name, metrics in runs.items():
        with mlflow.start_run(run_name=name):
            mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
            mlflow.log_param("dataset", bench["dataset"])


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    detector_history()
    bench = dict(dataset="synthetic seed=7 (wafer-level split 70/15/15)",
                 hardware=f"CPU only, {os.cpu_count()} cores, {platform.machine()}, torch {torch.__version__}")
    segmentation(bench)
    model = detection(bench)
    preprocessing(bench, model)
    classification(bench)
    anomaly(bench)
    latency(bench, model)
    (RESULTS / "benchmarks.json").write_text(json.dumps(bench, indent=1))
    log_mlflow(bench)
    print("done")


if __name__ == "__main__":
    main()
