# App developer handoff: AI backend

## What is being handed off

This folder is the AI/backend component. The app should call the API; it should not bundle Python, load the Python water pipeline, or contain server-side secrets. The API wraps two distinct models and keeps them independently callable:

| App feature | API route | Model used |
|---|---|---|
| Water estimate | `POST /water/predict` | `water_model/water_intake_model.joblib` |
| Egyptian dish and calorie estimate | `POST /food/predict` | `food_model/final_model.tflite` plus its labels and calorie table |

Calling one endpoint does not load or call the other model. The FastAPI service loads each artifact lazily on the first call to that route and reuses it for later calls.

## Base URL

For local development on the same computer: `http://127.0.0.1:8000`.

For a phone app connecting to a development PC on the same Wi-Fi, run the API bound to `0.0.0.0`, then use the PC's LAN address, e.g. `http://192.168.1.20:8000`. `127.0.0.1` from a phone points to the phone itself. For a deployed app, the app developer should deploy the API behind HTTPS and use that deployed origin as `API_BASE`.

Interactive API schema: `{API_BASE}/docs`. Health/status route: `GET {API_BASE}/health`.

## Water feature

Send JSON to `POST /water/predict`:

```json
{
  "age_years": 30,
  "weight_kg": 65
}
```

Required fields are `age_years` and `weight_kg`; age can be decimal for children under 2 (for example 0.5 means six months). The response includes:

```json
{
  "model": "water_intake_regression",
  "predicted_plain_water_intake_liters_day": 1.2,
  "target_meaning": "Plain water reported as consumed on one recall day in NHANES.",
  "not_a_medical_requirement": true
}
```

The numeric value above is only an example of response shape, not a guaranteed prediction for that profile. UI wording must say **estimated recalled plain-water intake**. The training target is yesterday's reported plain water, not required intake, total fluids, or medical advice. Its held-out R² was 0.095 (MAE about 0.755 L/day), so it is an educational prototype with limited predictive value.

## Food photo feature

Send a `multipart/form-data` request to `POST /food/predict`:

| Field | Required | Value |
|---|---|---|
| `image` | Yes | One JPG, PNG, or WebP photo, maximum 12 MB |
| `portion_multiplier` | No | Number from 0.25 to 4.0; defaults to 1.0 |
| `dish_id_override` | No | Optional correction selected by the customer |

The response contains `predicted_dish`, `selected_dish`, `confidence`, `top_suggestions`, `estimated_portion_g`, `estimated_calories_kcal`, `calorie_source_url`, and an `estimate_limit` message. `estimated_calories_kcal` is calculated from the reference portion calories multiplied by `portion_multiplier`; it is not visually measured from the plate.

Supported correction IDs: `fattah_beef`, `ful_medames`, `hawawshi`, `koshari`, `kunafa`, `mahshi_kousa`, `baked_sweet_potato`, `taameya`, `umm_ali`.

If the app has a weighed portion in grams, use `portion_multiplier = weighed_grams / reference_portion_g` (read `reference_portion_g` from the first response, or use the source table). If it does not know portion weight, show the standard-serving estimate and let the customer adjust the multiplier. Explain that home/restaurant recipes and toppings change calories.

### JavaScript example: water

```javascript
const response = await fetch(`${API_BASE}/water/predict`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ age_years: 30, weight_kg: 65 })
});
if (!response.ok) throw new Error(`Water API failed: ${response.status}`);
const estimate = await response.json();
```

### JavaScript example: food photo

```javascript
const body = new FormData();
body.append("image", imageFile);
body.append("portion_multiplier", "1.0");
const response = await fetch(`${API_BASE}/food/predict`, { method: "POST", body });
if (!response.ok) throw new Error(`Food API failed: ${response.status}`);
const estimate = await response.json();
```

Do not manually set `Content-Type` for `FormData`; the browser adds the multipart boundary. In Flutter or another native app, send the image as multipart using that framework's HTTP client.

## Errors and behavior

- `400`: image file could not be decoded; ask user for a JPG, PNG, or WebP.
- `413`: image is larger than 12 MB; compress or resize before upload.
- `422`: missing/invalid fields or unsupported `dish_id_override`.
- `503`: model artifact or model runtime is unavailable; show a retry/service-unavailable message.
- Network/timeout: handle like any backend request; do not block the rest of the app.

Call only the model route needed for the current screen/action. For example, opening the food scanner should call `/food/predict` only; it should not send age or weight. Opening water estimation should call `/water/predict` only; it should not upload a photo.

## Local setup for the AI developer

From this folder in PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

The backend uses Python 3.14 because the Windows LiteRT wheel for the food model is published for that Python version. Set `CORS_ORIGINS` to the exact web frontend origins when running a browser client. Native mobile HTTP clients do not use browser CORS. Before public deployment, the app developer/hosting owner must configure HTTPS, authentication, rate limits, and data retention/privacy rules.

## Model ownership and updates

- Water artifact and training files are in `water_model/`. The app developer should not retrain it. If the AI owner replaces the artifact, keep the route contract stable or coordinate an API version update.
- Food weights, labels, and calorie-reference rows are in `food_model/`. Keep class labels, mapping in `api.py`, and calorie rows in sync when updating the classifier.
- The public classifier's README claims MIT licensing but its repository has no separate license file. Confirm the authors' reuse terms before redistributing or commercial release.
