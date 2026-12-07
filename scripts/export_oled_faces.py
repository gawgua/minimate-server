import argparse
import base64
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "minimate-esp32s3-client" / "face_frames_128x64.h"
OUTPUT = ROOT / "app" / "oled_faces.json"
FRAME_BYTES = 128 * 64 // 8


def export(header: Path) -> dict:
    """Read the sketch's generated face header into the simulator's JSON form."""
    text = header.read_text()

    def constant(name):
        match = re.search(rf"constexpr uint8_t {name} = (\d+);", text)
        if not match:
            raise ValueError(f"{header.name} has no {name}")
        return int(match[1])

    enum = re.search(r"enum class Face : uint8_t \{(.*?)\};", text, re.DOTALL)
    if not enum:
        raise ValueError(f"{header.name} has no Face enum")
    names = [n.strip().lower() for n in enum[1].split(",") if n.strip() and n.strip() != "Count"]
    frames = constant("FACE_OLED_FRAMES")
    body = text[text.index("face_oled_frames[") :]
    data = bytes(int(value, 16) for value in re.findall(r"0x([0-9A-Fa-f]{2})", body))
    if len(data) != len(names) * frames * FRAME_BYTES:
        raise ValueError(f"Expected {len(names) * frames * FRAME_BYTES} bytes, found {len(data)}")
    return {
        "fps": constant("FACE_OLED_FPS"),
        "frames": frames,
        "face_rows": constant("FACE_OLED_FACE_ROWS"),
        "faces": names,
        "data": base64.b64encode(data).decode(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export the ESP32 OLED faces for /simulate")
    parser.add_argument("header", type=Path, nargs="?", default=HEADER)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    faces = export(args.header)
    args.output.write_text(json.dumps(faces) + "\n")
    print(f"Wrote {len(faces['faces'])} faces x {faces['frames']} frames to {args.output}")


if __name__ == "__main__":
    main()
