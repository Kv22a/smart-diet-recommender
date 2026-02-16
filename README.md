# Smart Diet Recommender

Production-quality multipage Streamlit app for personalized diet recommendations with authentication, explainability, and history tracking.

## Features
- Email/password authentication with `bcrypt` hashing (no plaintext passwords).
- SQLite-backed storage for:
  - `users`
  - `profiles`
  - `history`
- First-run auto setup:
  - initializes SQLite schema
  - seeds demo user
  - loads model from `/models` if present
  - otherwise trains lightweight synthetic baseline and saves `models/model.joblib`
- Recommender output:
  - daily calorie target
  - macro split
  - hydration tips
  - substitutions for dietary preference and common allergies
  - full 7-day meal plan (breakfast/lunch/dinner/snacks)
- Explainability:
  - SHAP (if available and compatible)
  - fallback to feature importance/permutation/rule-based explanation
- History page with filters and charts.
- Streamlit Community Cloud friendly (free-tier friendly stack, no paid APIs/services).

## Demo Credentials
- Email: `demo@smartdiet.local`
- Password: `Demo@12345`
- One-click demo login is also available from the UI.

## Screenshots (placeholders)
- `docs/screenshots/home.png`
- `docs/screenshots/profile.png`
- `docs/screenshots/recommender.png`
- `docs/screenshots/explainability.png`
- `docs/screenshots/history.png`

## Project Structure
```text
app.py
pages/
  1_Home.py
  2_Profile.py
  3_Recommender.py
  4_Explainability.py
  5_History.py
core/
  auth.py
  db.py
  model.py
  explain.py
  ui.py
assets/
.streamlit/
  config.toml
  secrets.toml.example
requirements.txt
README.md
```

## Local Run
1. Create and activate a virtual environment.
```powershell
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies.
```powershell
pip install -r requirements.txt
```

3. Create secrets file.
```powershell
Copy-Item .streamlit\secrets.toml.example .streamlit\secrets.toml
```
Then set:
```toml
APP_SECRET = "your-long-random-secret"
```

4. Run app.
```powershell
streamlit run app.py
```

## Streamlit Community Cloud Deployment
1. Push this repo to GitHub.
2. Open [https://share.streamlit.io](https://share.streamlit.io) and create a new app.
3. Select your repo and set `app.py` as entry point.
4. In app settings, add a secret:
   - `APP_SECRET = "<long-random-value>"`
5. Deploy.

No credit card, paid APIs, external DB, or payment integration is required.

## Replace Baseline Model With Real Model
If you have a trained model:
1. Put `*.joblib` or `*.pkl` in `/models` (prefer `models/model.joblib`).
2. Restart the app.
3. The app will load that model instead of synthetic baseline.

Recommended artifact format:
```python
{
  "model": trained_estimator_or_pipeline,
  "feature_columns": [...],
  "background_X": pandas_dataframe,  # optional, for explainability
  "background_y": pandas_series,     # optional, for permutation fallback
  "metadata": {...}
}
```

If your model is a bare estimator, the app still attempts prediction and falls back to rule-based calories on incompatibility.

## Troubleshooting
- App warns about default `APP_SECRET`: set `.streamlit/secrets.toml`.
- No recommendations shown: complete Profile first.
- Explainability fallback appears: SHAP may be unavailable or incompatible; fallback methods are expected behavior on lightweight/cloud setups.
- First run can be slower: DB/model bootstrap occurs once.

## Notes
- This app provides general diet guidance and is not medical advice.
- For production medical use, integrate clinician-reviewed datasets and stricter validation workflows.
