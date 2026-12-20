# Andaaz Se — Verifiable Recipe Booklet

Turn cooking videos into clear, printable recipe booklets that honestly show **what is in the video** vs. **what is estimated by AI**.

Most Indian cooking videos teach *andaaz se*—by feel, not exact grams. Regular AI tools often guess quantities and present them as facts. **Andaaz Se** separates video observations from standardized chef recipes so you always know what you can trust.

---

## What It Generates

Every video produces a **3-page HTML recipe booklet**:

1. **Page 1 — As Seen in the Video:** Time-stamped cooking steps tagged by our Honesty Gate:
   - `Explicit` — stated in audio or on-screen text
   - `Visually Counted` — countable on screen
   - `Approximate` — estimated by the AI
   - `Unverifiable` — no reliable number available
2. **Page 2 — Chef's Standard Edition:** A clean, ready-to-cook recipe converted into standard metric and household units for your chosen serving size.
3. **Page 3 — Video vs. Chef Diff:** A side-by-side table explaining what changed between the video and the standard recipe, plus a **Pipeline Audit** footer.

---

## How It Works (Architecture)

```text
Cooking Video (.mp4)
  │
  ▼
L1: Tracker (layer1_tracker.py)
  Splits the video into cooking windows using YOLO + BoT-SORT.
  Falls back to 6-second uniform windows if tracking misses or times out.
  │
  ▼
L4: Honesty-Gated AI (layer4_recipe_engine.py)
  Uses Gemini to extract ingredients, actions, and quantities.
  Runs `enforce_gate()` to flag estimates and strip invalid counts.
  │
  ▼
L5: Booklet Builder (layer5_booklet.py)
  Compiles the 3-page HTML booklet and checks ingredient tags.
  │
  ▼
Amazon S3 (aws_storage.py)
  Uploads the files privately and generates a shareable presigned link.
```

---

## Tech Stack

- **App UI:** Streamlit (`app.py`)
- **Video Tracking:** YOLO + BoT-SORT (`ultralytics`, `opencv-python`)
- **AI Engine:** Google Gemini (`google-genai`, `pydantic`)
- **Cloud Storage:** Amazon S3 via `boto3` (`aws_storage.py`)

---

## Quick Start

### 1. Install dependencies

```bash
git clone <your-repo-url>
cd andaaz-se
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Add your API keys

Create a `.env` file in the project root (never commit `.env` to GitHub):

```env
GEMINI_API_KEY=your_gemini_api_key

# Optional — for Amazon S3 uploads and shareable links
AWS_ACCESS_KEY_ID=your_aws_access_key_id
AWS_SECRET_ACCESS_KEY=your_aws_secret_access_key
AWS_REGION=us-east-1
S3_BUCKET_NAME=your-s3-bucket-name
```

### 3. Run the app

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.
- **Mode A (Live Pipeline):** Upload your own `.mp4`, generate a booklet, and optionally upload it to S3.
- **Mode B (Sample Gallery):** View pre-built sample booklets instantly.

---

## Optional: Render a Demo Video Overlay

To burn the extracted ingredients, quantities, and Honesty Gate badge directly onto your video:

```bash
python render_hud.py \
  --video runs/<run_folder>/video.mp4 \
  --recipe runs/<run_folder>/recipe.json \
  --out runs/<run_folder>/demo_hud.mp4
```

---

## Transparency & Security Notes

- **Honesty Gate:** Uses code-enforced policy filtering and heuristic keyword checks—it is **not** independent ground-truth verification.
- **Fallback Visibility:** If tracking falls back to uniform slicing, both the app and the booklet explicitly label it.
- **AWS Safety:** Keep `.env` private and never commit AWS keys to GitHub.
