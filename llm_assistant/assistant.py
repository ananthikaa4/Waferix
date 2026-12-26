"""Answers questions about one inspection, grounded in its results and local notes.

Works offline. If WX_LLM_BASE_URL and WX_LLM_MODEL point at an OpenAI-compatible
server, the same retrieved context is sent there and the model writes the answer.
It never makes accept or reject decisions.
"""
import json
import re
import urllib.request
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from backend import config

SECTIONS = [s.strip() for s in
            (Path(__file__).parent / "knowledge" / "defects.md").read_text().split("## ") if s.strip()]
_vec = TfidfVectorizer(stop_words="english")
_matrix = _vec.fit_transform(SECTIONS)

NO_DECISION = ("I don't make accept or reject decisions. The results above are prototype estimates "
               "to support your own assessment.")


def retrieve(query, k=2):
    scores = (_matrix @ _vec.transform([query]).T).toarray().ravel()
    return [SECTIONS[i] for i in scores.argsort()[::-1][:k] if scores[i] > 0.05]


def summary(r):
    lines = [f"Wafer {r['wafer_id']}: {r['defect_count']} finding(s), highest risk {r['risk_level']}. "
             f"Anomaly score {r['anomaly_score']:.2f} against a threshold of {r['anomaly_threshold']:.2f}."]
    for i, d in enumerate(r["defects"], 1):
        conf = f", confidence {d['confidence']:.0%}" if d["confidence"] is not None else ""
        m = d["measurements"]
        lines.append(f"{i}. {d['defect_type'].replace('_', ' ')}: {m['area_px']} px² "
                     f"({m['width_px']}×{m['height_px']} px){conf}, severity {d['severity']} ({d['risk_level']}).")
    return "\n".join(lines)


def answer(question: str, record: dict) -> dict:
    q = question.lower()
    types = [d["defect_type"].replace("_", " ") for d in record["defects"]]
    notes = retrieve(q)
    if re.search(r"\b(accept|reject|pass|fail|scrap|ship)\b", q):
        text, notes = summary(record) + "\n\n" + NO_DECISION, []
    elif config.LLM_BASE_URL and config.LLM_MODEL:
        notes = list(dict.fromkeys(notes + [n for t in types for n in retrieve(t, 1)]))
        return dict(answer=_llm(question, record, notes), sources=[n.split("\n")[0] for n in notes], mode="llm")
    elif re.search(r"largest|biggest", q) and record["defects"]:
        d = max(record["defects"], key=lambda d: d["measurements"]["area_px"])
        text = f"The largest is a {d['defect_type'].replace('_', ' ')} covering {d['measurements']['area_px']} px²."
        notes = []
    elif re.search(r"explain|summar|what.*(found|detected|wrong)|defects|report|cause|why", q):
        notes = [n for t in dict.fromkeys(types) for n in retrieve(t, 1)]
        text = summary(record) + ("\n\n" + "\n\n".join(n.replace("\n", ": ", 1) for n in notes) if notes else "")
    elif notes:
        text = "\n\n".join(n.replace("\n", ": ", 1) for n in notes)
    else:
        text = ("I can summarise this inspection, name the largest defect, or explain defect types, "
                "severity, anomaly score, confidence and measurements.")
    return dict(answer=text, sources=[n.split("\n")[0] for n in notes], mode="offline")


def _llm(question, record, notes):
    slim = {k: record[k] for k in ("wafer_id", "risk_level", "anomaly_score", "anomaly_threshold")}
    slim["defects"] = [{k: d[k] for k in ("defect_type", "confidence", "severity", "measurements")}
                       for d in record["defects"]]
    system = ("You help an engineer read wafer inspection results. Use only the data and notes given. "
              "Never decide whether a wafer is accepted or rejected, and say when the data cannot answer.")
    body = json.dumps({"model": config.LLM_MODEL, "messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Data: {json.dumps(slim)}\nNotes: {notes}\nQuestion: {question}"}]}).encode()
    req = urllib.request.Request(config.LLM_BASE_URL.rstrip("/") + "/chat/completions", body,
                                 {"Content-Type": "application/json",
                                  "Authorization": f"Bearer {config.LLM_API_KEY}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)["choices"][0]["message"]["content"]
    except Exception as e:
        return f"The language model server could not be reached ({type(e).__name__}).\n\n{summary(record)}"
