# Student Performance Predictor — Deployment Package

This is the deployed version of the Linear Regression model from the Student Performance
Predictive Model final year project. It's a Streamlit web app: you fill in a student's
details in a form, and it predicts their final grade (G3, out of 20).

## What's in this folder

| File | What it is |
|---|---|
| `app.py` | The Streamlit web app (the UI and prediction logic) |
| `model.pkl` | The trained Linear Regression model (R² = 0.853 on the test set) |
| `scaler.pkl` | The StandardScaler fitted on the training data — needed to preprocess new inputs the same way |
| `artifact.pkl` | Extra metadata: feature column order, which columns are numeric, and encoding rules |
| `requirements.txt` | The Python packages needed to run the app |

**Important:** `model.pkl`, `scaler.pkl`, and `artifact.pkl` must stay in the same folder as
`app.py` — the app loads them automatically when it starts.

---

## Option A — Run it locally (fastest way to demo it to your supervisor)

1. Install Python 3.10+ if you don't already have it.
2. Open a terminal in this folder and run:
   ```
   pip install -r requirements.txt
   streamlit run app.py
   ```
3. It will automatically open in your browser at `http://localhost:8501`. That's it — fully working, no internet required.

---

## Option B — Deploy it online for free (Streamlit Community Cloud)

This gives you a real public link (e.g. `https://your-app-name.streamlit.app`) you can put in
your project report and show live during your defense.

1. **Create a free GitHub account** if you don't have one (github.com).
2. **Create a new GitHub repository** (e.g. `student-performance-predictor`) and upload all 5
   files in this folder to it (app.py, model.pkl, scaler.pkl, artifact.pkl, requirements.txt).
3. Go to **[share.streamlit.io](https://share.streamlit.io)** and sign in with your GitHub account.
4. Click **"New app"**, select your repository, branch `main`, and set the main file path to `app.py`.
5. Click **Deploy**. It takes 1–3 minutes to build. You'll get a public URL you can share with anyone.

That's the entire process — no server setup, no cost.

---

## How the app works (for your defense)

1. The form collects the same 32 raw input variables used in the original dataset (age, grades,
   family background, study time, etc.).
2. When you click **Predict**, the app applies the *exact same preprocessing* used during
   training: binary yes/no fields are encoded 0/1, multi-category fields (like mother's job) are
   one-hot encoded, and all numeric fields are scaled using the *same* scaler fitted on the
   original training data (not a new one — this matters, see Section 5 of your Code Explanation PDF).
3. The preprocessed input is fed into the saved Linear Regression model, which outputs a
   predicted G3 score.
4. The result is displayed with a simple visual indicator (green/blue/orange) suggesting whether
   the student may need academic support.

## If your supervisor asks "why does the model need saving separately?"

Training a model inside a Colab notebook only keeps it in memory for that session — once the
notebook closes, it's gone and would need retraining. Saving it with `joblib.dump()` turns it
into a permanent file that can be loaded instantly, anywhere, without retraining — which is
exactly what makes deployment possible.
