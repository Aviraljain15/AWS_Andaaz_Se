import os
import shutil
import time
from agent import run_andaaz_agent
from aws_helpers import (
    get_recipe_from_db,
    save_recipe_to_db,
    transcribe_video_s3,
    upload_to_s3,
)
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Andaaz Se API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.get("/")
def health():
  return {"status": "ok", "service": "Andaaz Se Agentic API"}


@app.post("/process-recipe")
async def process_recipe(
    file: UploadFile = File(...), use_aws_transcribe: bool = False
):
  """
    Uploads a cooking video, optionally runs S3 + Amazon Transcribe,
    runs the Scout -> Deep Zoom -> Critic agent, and saves to DynamoDB.
    """
  recipe_id = f"recipe_{int(time.time())}"
  local_path = os.path.join(UPLOAD_DIR, f"{recipe_id}_{file.filename}")

  with open(local_path, "wb") as buffer:
    shutil.copyfileobj(file.file, buffer)

  transcript = ""
  if use_aws_transcribe:
    try:
      s3_key = f"videos/{recipe_id}_{file.filename}"
      s3_uri = upload_to_s3(local_path, s3_key)
      tx = transcribe_video_s3(s3_uri, recipe_id=recipe_id)
      transcript = tx.get("transcript", "")
    except Exception as e:
      print(f"[AWS Fallback] Continuing visual-only: {e}")

  result = run_andaaz_agent(local_path, transcript=transcript)
  result["recipe_id"] = recipe_id
  result["filename"] = file.filename

  # Fix sequential step numbering after any Deep Zoom updates
  for idx, step in enumerate(result.get("steps", []), start=1):
    step["step_number"] = idx

  try:
    save_recipe_to_db(result)
  except Exception as e:
    print(f"[DynamoDB Warning] Could not save to DB: {e}")

  return result


@app.get("/recipes/{recipe_id}")
def get_recipe(recipe_id: str):
  item = get_recipe_from_db(recipe_id)
  if not item:
    return {"error": "Recipe not found"}
  return item