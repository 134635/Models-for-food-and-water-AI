"""Small API with independent water and food prediction routes."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path
import os

import joblib
import numpy as np
import pandas as pd
from ai_edge_litert.interpreter import Interpreter
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
WATER_MODEL_PATH = ROOT / "water_model" / "water_intake_model.joblib"
FOOD_MODEL_PATH = ROOT / "food_model" / "final_model.tflite"
FOOD_LABELS_PATH = ROOT / "food_model" / "labels.txt"
FOOD_CALORIES_PATH = ROOT / "food_model" / "egyptian_recipe_calories.csv"

app = FastAPI(
    title="Water and Egyptian Food Models API",
    version="1.0.0",
    description="Independent routes for the water-intake regression and Egyptian dish classifier.",
)

origins = [item.strip() for item in os.getenv(
    "CORS_ORIGINS", "http://localhost:3000,http://localhost:5173"
).split(",") if item.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class WaterRequest(BaseModel):
    age_years: float = Field(ge=0, le=80, description="Age in years; use decimals for infants under 2")
    weight_kg: float = Field(gt=0, le=300, description="Body weight in kilograms")


@lru_cache(maxsize=1)
def load_water_model():
    if not WATER_MODEL_PATH.exists():
        raise FileNotFoundError(f"Water model file not found: {WATER_MODEL_PATH}")
    return joblib.load(WATER_MODEL_PATH)


@lru_cache(maxsize=1)
def load_food_model():
    if not FOOD_MODEL_PATH.exists() or not FOOD_LABELS_PATH.exists():
        raise FileNotFoundError("Food model or its labels file is missing.")
    interpreter = Interpreter(model_path=str(FOOD_MODEL_PATH))
    interpreter.allocate_tensors()
    labels = [line.strip() for line in FOOD_LABELS_PATH.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    input_info = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]
    if int(output_info["shape"][-1]) != len(labels):
        raise RuntimeError("The number of model outputs does not match labels.txt.")
    calories = pd.read_csv(FOOD_CALORIES_PATH).set_index("dish_id")
    label_to_id = {
        "Fattah": "fattah_beef",
        "Fool": "ful_medames",
        "Hawawshy": "hawawshi",
        "Koshari": "koshari",
        "Kunafa": "kunafa",
        "Mahshy El Kosa": "mahshi_kousa",
        "Ptata": "baked_sweet_potato",
        "Taameya": "taameya",
        "Umm Ali": "umm_ali",
    }
    if any(label not in label_to_id or label_to_id[label] not in calories.index for label in labels):
        raise RuntimeError("At least one model label has no calorie-reference row.")
    return interpreter, input_info, output_info, labels, calories, label_to_id


def classify_food(image: Image.Image, interpreter, input_info, output_info, labels, top_k=3):
    height, width = (int(value) for value in input_info["shape"][1:3])
    resized = image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32)
    if np.issubdtype(input_info["dtype"], np.integer):
        scale, zero = input_info["quantization"]
        if scale:
            array = np.rint(array / scale + zero)
        array = np.clip(array, np.iinfo(input_info["dtype"]).min, np.iinfo(input_info["dtype"]).max)
    else:
        array = array / 127.5 - 1.0
    interpreter.set_tensor(input_info["index"], array.astype(input_info["dtype"])[None, ...])
    interpreter.invoke()
    scores = interpreter.get_tensor(output_info["index"])[0].astype(np.float64)
    if not np.all(np.isfinite(scores)):
        raise RuntimeError("The food model returned invalid scores.")
    if np.any(scores < 0) or not np.isclose(scores.sum(), 1.0, atol=0.05):
        scores = np.exp(scores - scores.max())
        scores /= scores.sum()
    indices = np.argsort(scores)[::-1][:min(top_k, len(labels))]
    return [(labels[index], float(scores[index])) for index in indices]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "water_model_file_present": WATER_MODEL_PATH.exists(),
        "food_model_file_present": FOOD_MODEL_PATH.exists() and FOOD_LABELS_PATH.exists(),
        "independent_routes": ["/water/predict", "/food/predict"],
    }


@app.post("/water/predict")
def predict_water(request: WaterRequest):
    """Predict recalled plain-water intake, not a recommended water requirement."""
    try:
        model = load_water_model()
    except (FileNotFoundError, OSError, ValueError) as error:
        raise HTTPException(status_code=503, detail=f"Water model unavailable: {error}") from error
    row = pd.DataFrame([{"age_years": request.age_years, "weight_kg": request.weight_kg}])
    estimate = max(0.0, float(model.predict(row)[0]))
    return {
        "model": "water_intake_regression",
        "predicted_plain_water_intake_liters_day": round(estimate, 2),
        "target_meaning": "Plain water reported as consumed on one recall day in NHANES.",
        "not_a_medical_requirement": True,
    }


@app.post("/food/predict")
async def predict_food(
    image: UploadFile = File(...),
    portion_multiplier: float = Form(1.0, ge=0.25, le=4.0),
    dish_id_override: str | None = Form(None),
):
    """Classify one dish image and estimate calories from its reference portion."""
    try:
        model, input_info, output_info, labels, calories, label_to_id = load_food_model()
    except (FileNotFoundError, OSError, ValueError, RuntimeError) as error:
        raise HTTPException(status_code=503, detail=f"Food model unavailable: {error}") from error
    try:
        raw = await image.read()
        if len(raw) > 12 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Image is too large; maximum size is 12 MB.")
        with Image.open(BytesIO(raw)) as opened:
            photo = opened.convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(status_code=400, detail="Upload a valid JPG, PNG, or WebP image.") from error
    suggestions = classify_food(photo, model, input_info, output_info, labels)
    predicted_label, confidence = suggestions[0]
    selected_dish_id = dish_id_override or label_to_id[predicted_label]
    if selected_dish_id not in calories.index:
        raise HTTPException(status_code=422, detail="Unknown dish_id_override. Check /docs for the supported dish IDs.")
    row = calories.loc[selected_dish_id]
    base_calories = float(row["calories_kcal"])
    reference_grams = float(row["portion_g"])
    selected_label = next((label for label, dish_id in label_to_id.items() if dish_id == selected_dish_id), predicted_label)
    return {
        "model": "egyptian_dish_classifier",
        "predicted_dish": predicted_label,
        "selected_dish": selected_label,
        "dish_id": selected_dish_id,
        "confidence": round(confidence, 4),
        "portion_multiplier": portion_multiplier,
        "reference_portion_g": reference_grams,
        "estimated_portion_g": round(reference_grams * portion_multiplier, 1),
        "estimated_calories_kcal": round(base_calories * portion_multiplier),
        "calories_per_100g_reference": float(row["calories_per_100g"]),
        "calorie_source": str(row["source_name"]),
        "calorie_source_url": str(row["source_url"]),
        "recipe_note": str(row["recipe_note"]),
        "top_suggestions": [{"dish": label, "confidence": round(score, 4)} for label, score in suggestions],
        "estimate_limit": "The photo classifier does not measure actual grams or determine hidden ingredients; use the portion multiplier or a scale for a closer estimate.",
    }
