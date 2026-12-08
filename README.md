# Gone Phishing: AI-Assisted Email Safety Checker

A web application that checks whether an email is likely to be phishing. Upload an `.eml`
file, click **Analyze**, and get a 0–100 safety score (100 = safest). For emails classified
as phishing, Google Gemini explains in plain language why the email looks unsafe. If Gemini is unavailable, you still get the classification and score.

**Live site:** https://gone-phishing.onrender.com/
(Free hosting: the first load after a quiet period can take up to a minute while the server wakes up.)

Software Engineering capstone project by Joshua Fielder, Ikenna Valeria Anyanwu and Moulc Doumbia.

---

## 1. Quickest way to try it (no setup)

1. Open the live site.
2. Drag one of the emails from `test_emails/` onto the page (or click to choose it), then click **Analyze**.

| File | What you should see |
|---|---|
| `demo_phishing.eml` | **Phishing**, low safety score, findings (warning signs, suspicious words, links), and a Gemini explanation or an "explanation unavailable" notice |
| `demo_safe.eml` | **Safe**, high safety score, no explanation needed |
| `tc04_empty.eml` | Error: the file is empty |
| `tc05_over_10mb.eml` | Error: the file is too large (10 MB limit) |
| `tc06_no_from_header.eml` | Error: the file could not be read as an email |
| any non-`.eml` file | Error: unsupported file type |

The Gemini free tier is often busy. When it is, phishing results show the score with an
"explanation unavailable" notice. That is the intended fallback (requirement FR-06), not an error.

---

## 2. Running it on your own computer

### Requirements
- Python 3 (developed with Python 3.15.1) and pip
- The packages in `requirements.txt`. The versions are pinned. In particular,
  **scikit-learn must be 1.9.1**: the saved model only loads with the version it was trained with.

### Steps

**Windows (Command Prompt)**
```
cd path\to\gone-phishing
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

**macOS / Linux**
```
cd path/to/gone-phishing
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Then open **http://127.0.0.1:8000** and upload the files from `test_emails/`.

### Optional settings (`.env`)
The app runs without any keys:

| Missing setting | What happens |
|---|---|
| no `GEMINI_API_KEY` | Phishing results show the "explanation unavailable" notice |
| no `DATABASE_URL` | Analyses work, but nothing is saved |

To turn these on, copy `.env.example` to `.env` and fill in:

```
GEMINI_API_KEY=your-key-from-aistudio.google.com
DATABASE_URL=postgresql://user:password@host/dbname?sslmode=require
```

`.env` is listed in `.gitignore` and must never be committed.

On Windows, clicking inside the Command Prompt window can pause the server (QuickEdit mode).
If the page hangs on "Analyzing", press **Esc** in that window.

---

## 3. Running the tests

From the project folder (with the virtual environment active):

```
python -m unittest discover -v
```

This runs all the unit and integration tests, about 70 of them. They need no internet or keys:
- Gemini is replaced with a stand-in.
- The database tests are **skipped** unless `TEST_DATABASE_URL` points to a separate test database.

Run one class's tests on its own, for example:
```
python -m unittest test_eml_validator -v
```

| Test file | Covers |
|---|---|
| `test_eml_validator.py` | file type, empty file, size limit, missing headers, binary files |
| `test_email_model.py` | extracting sender, subject, body and links (including hidden HTML links) |
| `test_analysis_result.py` | the result object and explanation status |
| `test_phishing_detector.py` | loading the model, scoring, findings |
| `test_ai_explainer.py` | Gemini success, timeouts, busy errors, cooldown, missing key |
| `test_email_analysis_service.py` | the full pipeline; only phishing is saved; fallback when Gemini or the database fails |
| `test_database_manager.py` | creating, checking and using the tables (needs `TEST_DATABASE_URL`) |
---

## 4. The machine-learning model

The trained model is included at `ml/models/phishing_model.joblib`, so no training is
needed to run the app. To score emails from the command line:
```
python -m ml.predict_email test_emails/demo_phishing.eml test_emails/demo_safe.eml
```

**Tech stack:**
- Python, FastAPI, Uvicorn
- scikit-learn
- Google Gemini Flash (google-genai)
- PostgreSQL on Neon (psycopg 3)
- HTML, CSS and JavaScript
- Hosted on Render

---

## 5. Deployment (Render)

- Render builds from this repository and redeploys automatically on every push.
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- Environment variables: `DATABASE_URL` and `GEMINI_API_KEY`, set in Render's
  Environment settings and never committed.

---

## 6. Privacy

- Only emails classified as phishing are stored. Safe emails are never saved.
- For phishing emails, the findings and the first 1,500 characters of the email are sent to Google's
  Gemini API. On the free tier, Google may use this content to improve its products.
- Please don't upload emails containing passwords, financial details or other sensitive
  personal information.

## Use of generative AI

Claude (Anthropic) assisted with code generation, tests, setup guides and documentation.
ChatGPT (OpenAI) assisted with connecting Neon to Render. See the project report for details.