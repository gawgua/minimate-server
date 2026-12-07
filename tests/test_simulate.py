import base64
import json
import re
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.protocol import INTENT_LABELS, REPLY_MAX_SECONDS
from app.simulate import HERE
from scripts import export_oled_faces

FACES = ("idle", "listening", "processing", "speaking", "clarification", "error")


def test_simulator_is_served_locally(client):
    page = client.get("/simulate")
    assert page.status_code == 200 and page.headers["cache-control"] == "no-store"
    assert 'id="oled"' in page.text and "/ws/asr" in page.text
    faces = client.get("/simulate/faces.json").json()
    assert faces["faces"] == list(FACES)
    assert len(base64.b64decode(faces["data"])) == len(FACES) * faces["frames"] * 1024
    assert 0 < faces["face_rows"] <= 64 and faces["fps"] > 0
    assert 'href="/simulate"' in client.get("/dashboard").text


def test_simulator_refuses_remote_clients():
    with closing(TestClient(app, base_url="http://localhost", client=("192.0.2.9", 1))) as remote:
        for path in ("/simulate", "/simulate/faces.json"):
            assert remote.get(path).status_code == 403


def test_page_constants_match_the_protocol():
    page = (HERE / "simulate.html").read_text()
    names = re.search(r"const INTENT_NAMES = (\[.*?\]);", page, re.DOTALL)[1]
    assert json.loads(names) == list(INTENT_LABELS)
    assert f"const REPLY_MAX_BYTES = SAMPLE_RATE * 2 * {REPLY_MAX_SECONDS};" in page


def write_header(path, frames=2, faces=FACES):
    enum = "".join(f"  {name.title()},\n" for name in faces)
    body = ",".join("0x5A" for _ in range(len(faces) * frames * 1024))
    path.write_text(
        f"constexpr uint8_t FACE_OLED_FPS = 15;\nconstexpr uint8_t FACE_OLED_FRAMES = {frames};\n"
        f"constexpr uint8_t FACE_OLED_FACE_ROWS = 62;\n"
        f"enum class Face : uint8_t {{\n{enum}  Count,\n}};\n"
        f"const uint8_t face_oled_frames[6][{frames}][1024] = {{ {body} }};\n"
    )


def test_export_oled_faces(tmp_path):
    header, output = tmp_path / "faces.h", tmp_path / "faces.json"
    write_header(header)
    export_oled_faces.main([str(header), "--output", str(output)])
    faces = json.loads(output.read_text())
    assert (faces["fps"], faces["frames"], faces["face_rows"]) == (15, 2, 62)
    assert faces["faces"] == list(FACES)
    assert base64.b64decode(faces["data"]) == b"\x5a" * (6 * 2 * 1024)
    header.write_text(header.read_text().replace("0x5A,0x5A", "0x5A", 1))
    with pytest.raises(ValueError, match="Expected"):
        export_oled_faces.export(header)
