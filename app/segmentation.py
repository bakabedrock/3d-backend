from ultralytics import YOLO
from PIL import Image
import io
import base64
import numpy as np

model = YOLO("yolov8n-seg.pt")


def mask_to_base64(mask_array):
    img = Image.fromarray(mask_array.astype(np.uint8), mode="L")
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def save_mask(mask_array, path):
    img = Image.fromarray(mask_array.astype(np.uint8), mode="L")
    img.save(path)


def segment_people(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    results = model(image)

    if not results or results[0].masks is None:
        return {
            "people_count": 0,
            "combined_mask": None,
            "person_masks": []
        }

    r = results[0]
    boxes = r.boxes
    masks = r.masks.data.cpu().numpy()

    person_masks = []

    for i, box in enumerate(boxes):
        cls = int(box.cls[0])
        if cls == 0:
            mask = (masks[i] * 255).astype(np.uint8)
            person_masks.append(mask)

    if len(person_masks) == 0:
        return {
            "people_count": 0,
            "combined_mask": None,
            "person_masks": []
        }

    combined_mask = np.maximum.reduce(person_masks)

    save_mask(combined_mask, "combined_mask.png")

    for idx, mask in enumerate(person_masks):
        save_mask(mask, f"person_mask_{idx + 1}.png")

    return {
        "people_count": len(person_masks),
        "combined_mask": mask_to_base64(combined_mask),
        "person_masks": [mask_to_base64(m) for m in person_masks]
    }