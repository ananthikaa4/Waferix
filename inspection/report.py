"""Structured inspection reports as JSON, CSV and printable HTML."""
import csv
import html
import io

DISCLAIMER = ("Prototype output. Risk scores are unvalidated estimates and model confidence does not "
              "guarantee physical correctness. No accept or reject decision is made.")


def build(inspection: dict, defects: list[dict]) -> dict:
    return dict(
        inspection_id=inspection["inspection_id"], wafer_id=inspection["wafer_id"],
        batch_id=inspection["batch_id"], equipment_id=inspection["equipment_id"],
        created_at=inspection["created_at"], status=inspection["status"],
        model_version=inspection["model_version"], image_size=[inspection["width"], inspection["height"]],
        defect_count=len(defects), defect_categories=sorted({d["defect_type"] for d in defects}),
        anomaly=dict(score=inspection["anomaly_score"], threshold=inspection["anomaly_threshold"],
                     is_anomalous=inspection["is_anomalous"]),
        highest_risk=inspection["risk_level"], latency_ms=inspection["latency_ms"],
        defects=defects, disclaimer=DISCLAIMER)


def to_csv(report: dict) -> str:
    buf = io.StringIO()
    cols = ["inspection_id", "wafer_id", "defect_id", "defect_type", "confidence", "severity", "risk_level",
            "area_px", "perimeter_px", "width_px", "height_px", "aspect_ratio", "circularity",
            "centroid_x", "centroid_y", "orientation_deg", "area_um2"]
    w = csv.DictWriter(buf, cols)
    w.writeheader()
    for d in report["defects"]:
        m = d["measurements"]
        row = {**m, **d, "inspection_id": report["inspection_id"], "wafer_id": report["wafer_id"],
               "centroid_x": m["centroid"][0], "centroid_y": m["centroid"][1],
               "area_um2": m.get("physical", {}).get("area_um2", "")}
        # Stop spreadsheet programs from treating user text as a formula.
        if str(row["wafer_id"]).startswith(("=", "+", "-", "@")):
            row["wafer_id"] = "'" + row["wafer_id"]
        w.writerow({k: row.get(k, "") for k in cols})
    return buf.getvalue()


def to_html(report: dict, overlay_url: str) -> str:
    e = lambda v: html.escape("" if v is None else str(v))
    rows = "".join(
        f"<tr><td>{i}</td><td>{e(d['defect_type'])}</td><td>{'' if d['confidence'] is None else format(d['confidence'], '.0%')}</td>"
        f"<td>{d['measurements']['area_px']}</td><td>{d['measurements']['width_px']}×{d['measurements']['height_px']}</td>"
        f"<td>{d['measurements']['circularity']}</td><td>{d['severity']} ({e(d['risk_level'])})</td></tr>"
        for i, d in enumerate(report["defects"], 1))
    a = report["anomaly"]
    return f"""<!doctype html><meta charset="utf-8"><title>Inspection {e(report['inspection_id'])}</title>
<style>body{{font:14px system-ui;max-width:900px;margin:32px auto;padding:0 16px}}table{{border-collapse:collapse;width:100%}}
body{{background:#faf7ef;color:#2a2a1f}}h1{{color:#5c6b2a}}td,th{{border:1px solid #ddd2bb;padding:6px;text-align:left}}img{{max-width:100%}}</style>
<h1>Waferix inspection report</h1>
<p>Wafer <b>{e(report['wafer_id'])}</b> · Batch {e(report['batch_id']) or '—'} · Equipment {e(report['equipment_id']) or '—'}<br>
Inspection {e(report['inspection_id'])} · {e(report['created_at'])} · Models {e(report['model_version'])}</p>
<p>Defects: <b>{report['defect_count']}</b> · Highest risk: <b>{e(report['highest_risk'])}</b> ·
Anomaly score {a['score']:.2f} (threshold {a['threshold']:.2f})</p>
<img src="{e(overlay_url)}" alt="annotated wafer image">
<table><tr><th>#</th><th>Type</th><th>Confidence</th><th>Area px</th><th>Box px</th><th>Circularity</th><th>Risk</th></tr>{rows}</table>
<p><small>{e(report['disclaimer'])}</small></p>"""
