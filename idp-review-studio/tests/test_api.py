import os, sys, tempfile, random
_tmp = tempfile.mkdtemp()
os.environ["IDP_DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"; os.environ["IDP_UPLOAD_DIR"] = _tmp
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import cv2
from fastapi.testclient import TestClient
from generate_data import make_record, lines_of, render, degrade
from api import app
client = TestClient(app)

def sample_png():
    rng = random.Random(1); img = degrade(render(lines_of(make_record(rng))), rng)
    p = os.path.join(_tmp, "s.png"); cv2.imwrite(p, img); return p

def test_health(): assert client.get("/health").json() == {"status": "ok"}

def test_rejects_wrong_type():
    r = client.post("/documents", files={"file": ("a.txt", b"hello", "text/plain")}); assert r.status_code == 400

def test_rejects_fake_image():
    r = client.post("/documents", files={"file": ("a.png", b"not an image", "image/png")}); assert r.status_code == 400

def test_upload_review_approve_export():
    r = client.post("/documents", files={"file": ("s.png", open(sample_png(), "rb"), "image/png")}, headers={"X-User": "kamrul"})
    assert r.status_code == 200; d = r.json(); assert set(d["fields"]) >= {"phone", "nid", "email"}
    i = d["id"]
    assert client.put(f"/documents/{i}/fields", json={"fields": {"phone": "01711111111"}}).json()["fields"]["phone"]["value"] == "01711111111"
    assert client.put(f"/documents/{i}/fields", json={"fields": {"bogus": "x"}}).status_code == 400
    assert client.post(f"/documents/{i}/approve").json()["status"] == "approved"
    assert "01711111111" in client.get("/export?format=csv").text
    assert client.get("/analytics/summary").json()["approved"] == 1
    assert client.get("/documents/9999").status_code == 404
