"""Create a local, non-sensitive functional vision fixture; no AI generation."""
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "assets/fixtures/shapes.png"
path.parent.mkdir(parents=True, exist_ok=True)
image = Image.new("RGB", (512, 384), "white")
draw = ImageDraw.Draw(image)
draw.ellipse((48, 112, 208, 272), fill=(255, 0, 0))
draw.rectangle((304, 112, 464, 272), fill=(0, 0, 255))
image.save(path)
record = {
    "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    "dimensions": [512, 384], "mode": "RGB",
    "provenance": "Locally generated using Pillow by scripts/fixture.py; no external image or personal data.",
    "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "background": "white", "left": {"shape": "circle", "rgb": [255, 0, 0], "box": [48, 112, 208, 272]},
    "right": {"shape": "square", "rgb": [0, 0, 255], "box": [304, 112, 464, 272]},
    "qualification": "Functional vision smoke test only; not real-world perception qualification.",
}
(ROOT / "fixture-manifest.json").write_text(json.dumps(record, indent=2) + "\n")
print(f"Created synthetic functional vision fixture: {path}")
