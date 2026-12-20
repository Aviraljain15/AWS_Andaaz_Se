# Andaaz Se — Verifiable Recipe Booklets

Andaaz Se turns a cooking video into two views: policy-filtered telemetry from the video and a model-authored standard recipe with a gap diff. The Streamlit app is the active demo.

## Pipeline

- **L1:** YOLO + BoT-SORT proposes cooking interaction windows. If it produces fewer than two windows, the app makes six-second uniform slices.
- **L4:** Gemini analyzes sampled frames and, when available, window audio. Code filters quantities according to each window's evidence label. Missing labels default to `Approximate`.
- **L5:** Gemini writes a chef-standard recipe and gap diff, then creates a self-contained HTML booklet. Source-tag downgrades use heuristic keyword matches.
- **S3 (optional):** Uploads the source video and three generated artifacts, then provides temporary presigned GET links.

The second Streamlit tab shows pre-generated samples without API calls. `main.py` is a legacy FastAPI/agent path; it does not run this L1 → L4 → L5 booklet pipeline.

## Setup

Use Python 3.10 or newer:

```bash
python -m pip install -r requirements.txt
```

Install FFmpeg separately and put it on `PATH` for audio extraction. Layer 1 also expects `yolo26n.pt` in the project root; provide the model weights separately if they are not present.

Create a root `.env` with your own values. Do not commit the file:

```dotenv
GEMINI_API_KEY=replace_with_your_key
AWS_ACCESS_KEY_ID=replace_with_your_access_key
AWS_SECRET_ACCESS_KEY=replace_with_your_secret_key
AWS_REGION=ap-south-1
S3_BUCKET_NAME=your_private_bucket
```

The AWS entries are optional when running without S3. Start the active demo with:

```bash
streamlit run app.py
```

## Honesty Gate

The current Honesty Gate is code-enforced policy filtering, not independent verification. Explicit and Visually Counted labels rely on model-reported evidence sources; Approximate quantities are VLM estimates; Unverifiable quantities are removed. The output should be reviewed before treating recipe quantities as factual or safety-critical.
