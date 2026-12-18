import json
import os
import time
import urllib.request
import boto3
from dotenv import load_dotenv

load_dotenv()

REGION = os.getenv("AWS_REGION", "us-east-1")
BUCKET = os.getenv("S3_BUCKET", "andaaz-se-media-2026")
TABLE_NAME = os.getenv("DYNAMODB_TABLE", "AndaazRecipes")
CACHE_DIR = "cache"
os.makedirs(CACHE_DIR, exist_ok=True)

s3 = boto3.client("s3", region_name=REGION)
transcribe = boto3.client("transcribe", region_name=REGION)
dynamodb = boto3.resource("dynamodb", region_name=REGION)


def upload_to_s3(local_path: str, s3_key: str) -> str:
  """Uploads a local file to S3 and returns the s3:// URI."""
  s3.upload_file(local_path, BUCKET, s3_key)
  return f"s3://{BUCKET}/{s3_key}"


def get_presigned_url(s3_key: str, expires_in: int = 3600) -> str:
  """Generates a temporary URL for private S3 objects."""
  return s3.generate_presigned_url(
      "get_object",
      Params={"Bucket": BUCKET, "Key": s3_key},
      ExpiresIn=expires_in,
  )


def transcribe_video_s3(
    s3_uri: str, recipe_id: str, language_code: str = "en-IN"
) -> dict:
  """
  Runs Amazon Transcribe on an S3 video with local JSON caching.
  """
  cache_path = os.path.join(CACHE_DIR, f"{recipe_id}_transcript.json")
  if os.path.exists(cache_path):
    print(f"[CACHE] Loaded transcript from {cache_path}")
    with open(cache_path, "r", encoding="utf-8") as f:
      return json.load(f)

  job_name = f"andaaz-{recipe_id}-{int(time.time())}"
  media_format = s3_uri.rsplit(".", 1)[-1].lower()

  transcribe.start_transcription_job(
      TranscriptionJobName=job_name,
      Media={"MediaFileUri": s3_uri},
      MediaFormat=media_format
      if media_format in ("mp4", "mov", "wav", "mp3")
      else "mp4",
      LanguageCode=language_code,
  )

  print(f"[AWS Transcribe] Waiting for job {job_name}...")
  while True:
    status = transcribe.get_transcription_job(TranscriptionJobName=job_name)
    job_status = status["TranscriptionJob"]["TranscriptionJobStatus"]
    if job_status in ("COMPLETED", "FAILED"):
      break
    time.sleep(5)

  if job_status == "FAILED":
    raise RuntimeError(
        f"Transcribe failed: {status['TranscriptionJob'].get('FailureReason')}"
    )

  transcript_url = status["TranscriptionJob"]["Transcript"][
      "TranscriptFileUri"
  ]
  with urllib.request.urlopen(transcript_url) as resp:
    raw = json.loads(resp.read().decode("utf-8"))

  full_text = (
      raw.get("results", {}).get("transcripts", [{}])[0].get("transcript", "")
  )
  items = raw.get("results", {}).get("items", [])

  segments = []
  current_words, seg_start, seg_end = [], None, None
  for item in items:
    if item["type"] == "pronunciation":
      start = float(item["start_time"])
      end = float(item["end_time"])
      if seg_start is None:
        seg_start = start
      seg_end = end
      current_words.append(item["alternatives"][0]["content"])
      if end - seg_start >= 5.0:
        segments.append({
            "start": round(seg_start, 2),
            "end": round(seg_end, 2),
            "text": " ".join(current_words),
        })
        current_words, seg_start, seg_end = [], None, None

  if current_words and seg_start is not None:
    segments.append({
        "start": round(seg_start, 2),
        "end": round(seg_end, 2),
        "text": " ".join(current_words),
    })

  result = {"transcript": full_text, "segments": segments}
  with open(cache_path, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2, ensure_ascii=False)

  return result


def save_recipe_to_db(recipe_data: dict) -> None:
  """Saves the structured recipe JSON into DynamoDB (AndaazRecipes)."""
  table = dynamodb.Table(TABLE_NAME)
  table.put_item(Item=recipe_data)
  print(f"[DynamoDB] Saved recipe_id={recipe_data['recipe_id']}")


def get_recipe_from_db(recipe_id: str) -> dict | None:
  """Fetches a recipe by recipe_id from DynamoDB."""
  table = dynamodb.Table(TABLE_NAME)
  resp = table.get_item(Key={"recipe_id": recipe_id})
  return resp.get("Item")