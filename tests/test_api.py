"""End-to-end API tests using the trained models."""
import time

import pytest
from fastapi.testclient import TestClient

from computer_vision.common import DATA, MODELS

pytestmark = pytest.mark.skipif(not (MODELS / "patchcore.pt").exists(), reason="models not trained")


@pytest.fixture(scope="module")
def client():
    from backend.main import app
    with TestClient(app) as c:
        yield c


def wait(client, iid):
    for _ in range(600):
        r = client.get(f"/api/inspect/{iid}").json()
        if r["status"] in ("completed", "failed"):
            return r
        time.sleep(0.2)
    raise AssertionError("inspection did not finish")


def upload(client, name, **data):
    with open(DATA / "samples" / f"{name}.png", "rb") as f:
        return client.post("/api/inspect", files={"file": (f"{name}.png", f)}, data=data)


def test_full_inspection_flow(client):
    res = upload(client, "multi_defect", wafer_id="WAF-T1", pixels_per_um="12.5")
    assert res.status_code == 202
    iid = res.json()["inspection_id"]
    r = wait(client, iid)
    assert r["status"] == "completed", r["error"]
    assert {"particle", "scratch", "crack"} <= set(r["defect_types"])
    assert all("physical" in d["measurements"] for d in r["defects"])
    for path in ("image", "overlay", "layer/mask", "layer/heatmap"):
        assert client.get(f"/api/inspect/{iid}/{path}").headers["content-type"] == "image/png"
    for fmt in ("json", "csv", "html"):
        assert client.get(f"/api/inspect/{iid}/report.{fmt}").status_code == 200
    d = next(d for d in r["defects"] if d["has_explanation"])
    assert client.get(f"/api/defects/{d['defect_id']}/explanation").status_code == 200
    a = client.post("/api/assistant", json={"inspection_id": iid, "question": "Explain the defects"}).json()
    assert "WAF-T1" in a["answer"]
    a = client.post("/api/assistant", json={"inspection_id": iid, "question": "Should I reject it?"}).json()
    assert "don't make accept or reject" in a["answer"]
    stats = client.get("/api/statistics").json()
    assert stats["total_inspections"] >= 1 and stats["total_defects"] >= 3
    assert client.delete(f"/api/inspect/{iid}").status_code == 204
    assert client.get(f"/api/inspect/{iid}").status_code == 404


def test_large_image_is_tiled(client):
    r = wait(client, upload(client, "large_1536px").json()["inspection_id"])
    assert r["status"] == "completed" and r["width"] == 1536 and r["defect_count"] >= 6
    assert all(d["bounding_box"][2] <= 1536 for d in r["defects"])


def test_bad_requests(client):
    assert client.post("/api/inspect", files={"file": ("x.png", b"nope")}).status_code == 422
    assert upload(client, "clean", wafer_id="../../etc").status_code == 422
    assert upload(client, "clean", pixels_per_um="-1").status_code == 422
    assert client.get("/api/inspect/missing").status_code == 404
    assert client.post("/api/samples/..%2Fsecret/inspect").status_code in (404, 405)


def test_model_endpoint(client):
    assert len(client.get("/api/models").json()["versions"]) == 4
