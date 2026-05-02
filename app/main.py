from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pathlib import Path
from typing import List, Optional
import base64
import io
import json
import re
import time

import numpy as np
from PIL import Image

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for local/webflow testing. Lock this later in production.
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent.parent

UPLOADS_DIR = BASE_DIR / "cart_uploads"
SOURCE_IMAGES_DIR = UPLOADS_DIR / "source_images"
SCREENSHOTS_DIR = UPLOADS_DIR / "screenshots"
CART_ITEMS_DIR = UPLOADS_DIR / "cart_items"

DEBUG_COMBINED_MASK_PATH = BASE_DIR / "combined_mask.png"
DEBUG_PERSON_MASK_TEMPLATE = "person_mask_{}.png"

for folder in [UPLOADS_DIR, SOURCE_IMAGES_DIR, SCREENSHOTS_DIR, CART_ITEMS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

_yolo_model = None


def get_yolo_model():
    global _yolo_model
    if _yolo_model is not None:
        return _yolo_model

    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError("Ultralytics nije instaliran. Pokreni: pip install ultralytics") from exc

    _yolo_model = YOLO("yolov8n-seg.pt")
    return _yolo_model


@app.on_event("startup")
def warmup_model():
    try:
        get_yolo_model()
    except Exception as exc:
        print("YOLO warmup skipped:", exc)


def safe_name(value: str) -> str:
    value = str(value or "").strip()
    value = re.sub(r"[^a-zA-Z0-9_\-]+", "_", value)
    return value[:180] or "item"


def image_to_base64_png(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def save_data_url_png(data_url: str, output_path: Path):
    if not data_url:
        raise ValueError("Missing screenshot data URL")
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    output_path.write_bytes(base64.b64decode(encoded))


def clean_old_debug_masks():
    DEBUG_COMBINED_MASK_PATH.unlink(missing_ok=True)
    for path in BASE_DIR.glob("person_mask_*.png"):
        path.unlink(missing_ok=True)


@app.get("/")
def root():
    return {"status": "ok", "endpoints": ["/upload", "/cart/save", "/cart/items", "/cart/file/{folder}/{filename}"]}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    clean_old_debug_masks()

    contents = await file.read()

    try:
        pil_image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        return JSONResponse(status_code=400, content={"error": "Cannot read image file"})

    original_w, original_h = pil_image.size
    image_np = np.array(pil_image)

    try:
        model = get_yolo_model()
        results = model.predict(image_np, imgsz=640, classes=[0], conf=0.25, verbose=False)
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": "YOLO segmentation failed", "details": str(exc)})

    person_masks = []
    combined = np.zeros((original_h, original_w), dtype=np.uint8)

    if not results or results[0].masks is None or results[0].boxes is None:
        empty = Image.fromarray(combined, mode="L")
        empty.save(DEBUG_COMBINED_MASK_PATH)
        return {"people_count": 0, "person_masks": [], "combined_mask": image_to_base64_png(empty)}

    result = results[0]
    masks = result.masks.data.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)

    person_index = 0

    for index, cls_id in enumerate(classes):
        if cls_id != 0:
            continue

        mask = masks[index]
        mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
        mask_img = mask_img.resize((original_w, original_h), Image.Resampling.BILINEAR)

        mask_arr = np.array(mask_img)
        mask_arr = np.where(mask_arr > 127, 255, 0).astype(np.uint8)
        combined = np.maximum(combined, mask_arr)

        rgba = np.zeros((original_h, original_w, 4), dtype=np.uint8)
        rgba[:, :, 0] = 255
        rgba[:, :, 1] = 255
        rgba[:, :, 2] = 255
        rgba[:, :, 3] = mask_arr

        person_index += 1
        person_mask_img = Image.fromarray(rgba, mode="RGBA")
        person_mask_img.save(BASE_DIR / DEBUG_PERSON_MASK_TEMPLATE.format(person_index))
        person_masks.append(image_to_base64_png(person_mask_img))

    combined_rgba = np.zeros((original_h, original_w, 4), dtype=np.uint8)
    combined_rgba[:, :, 0] = 255
    combined_rgba[:, :, 1] = 255
    combined_rgba[:, :, 2] = 255
    combined_rgba[:, :, 3] = combined

    combined_img = Image.fromarray(combined_rgba, mode="RGBA")
    combined_img.save(DEBUG_COMBINED_MASK_PATH)

    return {
        "people_count": len(person_masks),
        "person_masks": person_masks,
        "combined_mask": image_to_base64_png(combined_img),
    }


@app.post("/cart/save")
async def save_cart_item(
    cart_id: str = Form(...),
    screenshot_id: str = Form(...),
    action_type: str = Form(...),
    article_id: str = Form(...),
    article_version: str = Form(...),
    selected_size: str = Form(...),
    selected_gender: str = Form(...),
    screenshot_data_url: str = Form(...),
    source_images: Optional[List[UploadFile]] = File(default=None),
):
    clean_cart_id = safe_name(cart_id)
    clean_screenshot_id = safe_name(screenshot_id)

    item_dir = CART_ITEMS_DIR / clean_cart_id
    item_dir.mkdir(parents=True, exist_ok=True)

    saved_source_images = []

    if source_images:
        for index, image in enumerate(source_images):
            suffix = Path(image.filename or f"source_{index}.png").suffix or ".png"
            source_id = f"img_{clean_cart_id}_{index + 1}"
            output_path = SOURCE_IMAGES_DIR / f"{source_id}{suffix}"
            output_path.write_bytes(await image.read())

            saved_source_images.append({
                "id": source_id,
                "filename": output_path.name,
                "url": f"/cart/file/source_images/{output_path.name}",
            })

    screenshot_path = SCREENSHOTS_DIR / f"{clean_screenshot_id}.png"
    save_data_url_png(screenshot_data_url, screenshot_path)

    payload = {
        "cart_id": clean_cart_id,
        "screenshot_id": clean_screenshot_id,
        "action_type": action_type,
        "article_id": article_id,
        "article_version": article_version,
        "selected_size": selected_size,
        "selected_gender": selected_gender,
        "source_images": saved_source_images,
        "screenshot_filename": screenshot_path.name,
        "screenshot_url": f"/cart/file/screenshots/{screenshot_path.name}",
        "created_at": int(time.time()),
    }

    metadata_path = item_dir / "metadata.json"
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return JSONResponse({
        "ok": True,
        "cart_id": clean_cart_id,
        "screenshot_id": clean_screenshot_id,
        "screenshot_url": payload["screenshot_url"],
        "saved_source_images": saved_source_images,
        "metadata_path": str(metadata_path),
    })


@app.get("/cart/items")
def get_cart_items():
    items = []

    for metadata_path in CART_ITEMS_DIR.glob("*/metadata.json"):
        try:
            item = json.loads(metadata_path.read_text(encoding="utf-8"))
            items.append(item)
        except Exception:
            continue

    items.sort(key=lambda item: item.get("created_at", 0), reverse=False)

    return {"items": items}


@app.get("/cart/file/{folder}/{filename}")
def get_cart_file(folder: str, filename: str):
    safe_folder = safe_name(folder)

    allowed_folders = {
        "screenshots": SCREENSHOTS_DIR,
        "source_images": SOURCE_IMAGES_DIR,
    }

    if safe_folder not in allowed_folders:
        return JSONResponse(status_code=404, content={"error": "Folder not allowed"})

    clean_filename = Path(filename).name
    file_path = allowed_folders[safe_folder] / clean_filename

    if not file_path.exists():
        return JSONResponse(
            status_code=404,
            content={
                "error": "File not found",
                "requested": clean_filename,
                "path": str(file_path),
            },
        )

    return FileResponse(file_path)

    # ADD THIS TO THE END OF app/main.py

from pydantic import BaseModel
import shutil

class CartActionRequest(BaseModel):
    cart_id: str
    suffix: str  # "c" or "b"

class CartDeleteRequest(BaseModel):
    cart_id: str


def replace_cart_suffix(cart_id: str, suffix: str) -> str:
    clean = safe_name(cart_id)
    parts = clean.split("_")
    if parts and parts[-1] in ["c", "b"]:
        parts[-1] = suffix
        return "_".join(parts)
    return f"{clean}_{suffix}"


@app.post("/cart/set-action")
def set_cart_action(req: CartActionRequest):
    old_id = safe_name(req.cart_id)
    suffix = safe_name(req.suffix).lower()

    if suffix not in ["c", "b"]:
        return JSONResponse(status_code=400, content={"error": "suffix must be c or b"})

    new_id = replace_cart_suffix(old_id, suffix)
    old_dir = CART_ITEMS_DIR / old_id
    new_dir = CART_ITEMS_DIR / new_id
    metadata_path = old_dir / "metadata.json"

    if not metadata_path.exists():
        return JSONResponse(status_code=404, content={"error": "metadata not found"})

    item = json.loads(metadata_path.read_text(encoding="utf-8"))

    old_screenshot = SCREENSHOTS_DIR / item.get("screenshot_filename", "")
    new_screenshot_id = f"s_{new_id}"
    new_screenshot = SCREENSHOTS_DIR / f"{new_screenshot_id}.png"

    if old_screenshot.exists():
        old_screenshot.rename(new_screenshot)

    item["cart_id"] = new_id
    item["screenshot_id"] = new_screenshot_id
    item["action_type"] = "buy" if suffix == "b" else "cart"
    item["screenshot_filename"] = new_screenshot.name
    item["screenshot_url"] = f"/cart/file/screenshots/{new_screenshot.name}"

    if new_dir.exists() and new_dir != old_dir:
        shutil.rmtree(new_dir)

    old_dir.rename(new_dir)
    (new_dir / "metadata.json").write_text(json.dumps(item, indent=2), encoding="utf-8")

    return {"ok": True, "old_cart_id": old_id, "new_cart_id": new_id, "item": item}


@app.post("/cart/delete")
def delete_cart_item(req: CartDeleteRequest):
    cart_id = safe_name(req.cart_id)
    item_dir = CART_ITEMS_DIR / cart_id
    metadata_path = item_dir / "metadata.json"

    if not metadata_path.exists():
        return JSONResponse(status_code=404, content={"error": "metadata not found"})

    item = json.loads(metadata_path.read_text(encoding="utf-8"))

    screenshot_filename = item.get("screenshot_filename")
    if screenshot_filename:
        (SCREENSHOTS_DIR / Path(screenshot_filename).name).unlink(missing_ok=True)

    for source in item.get("source_images", []):
        filename = source.get("filename")
        if filename:
            (SOURCE_IMAGES_DIR / Path(filename).name).unlink(missing_ok=True)

    shutil.rmtree(item_dir, ignore_errors=True)
    return {"ok": True, "deleted_cart_id": cart_id}
