# Andaaz Se — Verifiable Recipe Booklet

Turn cooking videos into transparent, dual-edition recipe booklets backed by a code-enforced Honesty Gate and private Amazon S3 sharing.

Most cooking videos teach *andaaz se*—by feel, not grams. Standard vision-language models quietly guess exact quantities and present them as fact. **Andaaz Se** separates what the video actually supports from standardized chef knowledge, producing a printable HTML booklet with explicit provenance tags.

---

## Architecture

```text
Cooking Video (.mp4)
  │
  ▼
L1 — Window Tracker (`layer1_tracker.py`)
  • YOLO + BoT-SORT tracking into active cooking windows
  • Automatic 6.0s uniform-grid fallback if tracking misses or times out
  │
  ▼
L4 — Honesty-Gated VLM (`layer4_recipe_engine.py`)
  • Gemini multimodal extraction (video windows + audio)
  • Code-enforced `enforce_gate()` policy filter:
      - Explicit / Visually Counted / Approximate / Unverifiable
      - Strips invalid non-integer quantities on Visually Counted entries
      - Records `label_source`, `evidence_source`, and `evidence_ref`
  │
  ▼
L5 — Booklet Composer (`layer5_booklet.py`)
  • Generates a 3-page standalone HTML booklet:
      - Page 1: As Seen in the Video (policy-filtered telemetry)
      - Page 2: Chef's Standard Edition (metric + household conversion)
      - Page 3: Video vs. Chef Gap Diff + Pipeline Audit
  • Heuristic keyword-match checks on Chef's Edition source tags
  │
  ▼
Amazon S3 (`aws_storage.py`)
  • Uploads video, `recipe.json`, `chef_booklet.json`, and `booklet.html`
  • Virtual-hosted addressing (`s3v4`) + private bucket
  • Generates presigned URLs for inline browser viewing
