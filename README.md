# AI nutrition project backend

This folder packages two independently callable models behind one FastAPI service. The models are kept separate and loaded only when their own prediction route is called:

- `POST /water/predict` loads `water_model/water_intake_model.joblib` only.
- `POST /food/predict` loads `food_model/final_model.tflite` only.

The app can call either route, both routes, or neither. Open `/docs` in a browser for interactive API documentation.

For the app developer, see [APP_INTEGRATION_GUIDE.md](APP_INTEGRATION_GUIDE.md) for request fields, response behavior, example app calls, and deployment handoff notes.

## Important meaning of the predictions

**Water:** the regression target is self-reported plain water consumed on one NHANES recall day. It is not total fluid, a hydration status, or a person's required water intake. The earlier held-out result was MAE about 0.755 L/day with R² about 0.095, so this is a weak educational baseline and should not be used for health advice.

**Food:** the model suggests a dish label from one image. Calories come from the dish's stored recipe reference multiplied by the portion multiplier supplied by the app. The image model does not measure serving weight or hidden ingredients. Send a weighed gram amount only if the frontend can determine it; otherwise label the output an estimate and let the customer adjust portion size. The calorie references and their sources are in `food_model/egyptian_recipe_calories.csv`.

## Install and run on Windows

The food model uses LiteRT. Use 64-bit Python 3.14 for this backend; the installed Python 3.15 environment in the existing water project is not the runtime for these dependencies. You can keep both Python versions installed.

In PowerShell, from this folder:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Then visit `http://127.0.0.1:8000/docs`. For the food route, pick an actual JPG, PNG, or WebP photo with one dish. The server accepts images up to 12 MB.

Quick health check from a second PowerShell window:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Quick water request:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/water/predict -ContentType 'application/json' -Body '{"age_years":30,"weight_kg":65}'
```

Quick food request (replace the example path with a real image file on your computer):

```powershell
curl.exe -X POST http://127.0.0.1:8000/food/predict -F "image=@C:\Users\bodi\Pictures\meal.jpg" -F "portion_multiplier=1.0"
```

## API contract for the app

### Water route

`POST /water/predict` with JSON:

```json
{"age_years": 30, "weight_kg": 65}
```

Age accepts 0 through 80, with decimal ages for children under 2; weight accepts a positive number up to 300 kg. Response includes `predicted_plain_water_intake_liters_day`. Name this in the UI as recalled plain-water intake, never as a daily requirement.

### Food route

`POST /food/predict` as multipart form data with:

- `image`: one image file
- `portion_multiplier`: optional number from 0.25 through 4.0; default 1.0
- `dish_id_override`: optional correction chosen by the customer from `top_suggestions`

Response includes predicted and selected dish, confidence, reference and estimated grams, estimated calories, reference source, and top suggestions. Supported dish IDs are `fattah_beef`, `ful_medames`, `hawawshi`, `koshari`, `kunafa`, `mahshi_kousa`, `baked_sweet_potato`, `taameya`, and `umm_ali`.

### Call from a mobile or web app

During local testing, `127.0.0.1` works only from the same computer. A phone must use the computer's LAN IP, for example `http://192.168.1.20:8000`, while both devices are on the same Wi-Fi. Set `CORS_ORIGINS` to the exact web-app origin if using a browser frontend; native mobile HTTP clients generally do not use browser CORS. The default allows `localhost:3000` and `localhost:5173`.

Example JavaScript water call:

```javascript
const response = await fetch(`${API_BASE}/water/predict`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ age_years: 30, weight_kg: 65 })
});
const result = await response.json();
```

Example JavaScript food call:

```javascript
const body = new FormData();
body.append("image", imageFile);
body.append("portion_multiplier", "1.0");
const response = await fetch(`${API_BASE}/food/predict`, { method: "POST", body });
const result = await response.json();
```

For a deployed app, run this API on a backend server and set `API_BASE` to its HTTPS address. Do not expose the local development server directly to the public internet; add authentication, HTTPS, and appropriate privacy controls before deployment.

## Files and retraining

- `water_model/`: saved water pipeline, its training script, processed NHANES table, and data dictionary. Running `train_model.py` there regenerates the model artifact.
- `food_model/`: TFLite classifier, class labels, calorie references, and per-reference source URLs.
- `api.py`: independent route implementations; each model is loaded lazily and cached separately.

The Egyptian classifier and labels were copied from [mohamed-geweida/motmaen-ai](https://github.com/mohamed-geweida/motmaen-ai). Its README says MIT, but the upstream repository has no separate LICENSE file; verify reuse terms with the authors before redistributing or using commercially. Training photos are not included.
