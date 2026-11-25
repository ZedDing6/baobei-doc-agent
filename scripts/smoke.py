"""Real model checks. Failure propagates as a nonzero exit code."""
from pathlib import Path
from PIL import Image, ImageDraw
from document_agent.models import OXR, LFM, release

image = Path("reports/smoke.png")
image.parent.mkdir(exist_ok=True)
canvas = Image.new("RGB", (640, 200), "white")
ImageDraw.Draw(canvas).text((30, 80), "POLICY: Accident admission has no waiting period.", fill="black", font_size=22)
canvas.save(image)
ocr = OXR("models/OXR-1.0")
text = ocr.parse(image)
print("OCR:", text, flush=True)
assert "accident" in text.lower()
del ocr
release()
model = LFM("models/LFM3-Omni-2B")
answer = model.answer("What is 2 + 2? Answer briefly.")
print("TEXT:", answer, flush=True)
assert "4" in answer
answer = model.answer("Read the sentence in the image.", image=image)
print("IMAGE:", answer, flush=True)
assert "accident" in answer.lower()
