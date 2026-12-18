import json
import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
import time
load_dotenv()

USE_BEDROCK = os.getenv("USE_BEDROCK", "false").lower() == "true"
REGION = os.getenv("AWS_REGION", "us-east-1")


class CookingStep(BaseModel):
  step_number: int
  timestamp_sec: float
  action: str = Field(description="e.g., Add ghee, stir carrots, add elaichi")
  ingredient: str
  quantity_estimate: str = Field(
      description="e.g., '2 tbsp', '1 handful', or 'unverifiable'"
  )
  evidence_type: str = Field(
      description="Explicit | Visually Counted | Approximate | Unverifiable"
  )
  quote_or_reason: str = Field(
      description="Exact transcript quote or visual observation justifying the count"
  )


class RecipeOutput(BaseModel):
  dish_name: str
  mode: str = Field(description="audio_visual or visual_only")
  steps: list[CookingStep]


PROMPT_TEMPLATE = """
You are Andaaz Se, a multimodal cooking video analyst.
Analyze the provided cooking video keyframes (in chronological order with timestamps)
and the optional transcript below.

Transcript (may be empty if video is muted):
{transcript}

Task:
1. Identify the dish name.
2. Detect cooking actions and ingredient additions across frames.
3. For each step, estimate the portion/count (e.g., pinches, spoons, splashes) and label evidence_type strictly as:
   - "Explicit" (spoken/shown exact measurement)
   - "Visually Counted" (clearly visible discrete spoons/pinches/items)
   - "Approximate" (visual estimate of pour/sprinkle)
   - "Unverifiable" (cannot tell safely)
4. Return ONLY valid JSON matching this schema:
{{
  "dish_name": "...",
  "mode": "{mode}",
  "steps": [
    {{
      "step_number": 1,
      "timestamp_sec": 0.0,
      "action": "...",
      "ingredient": "...",
      "quantity_estimate": "...",
      "evidence_type": "...",
      "quote_or_reason": "..."
    }}
  ]
}}
"""


def _read_image_bytes(path: str) -> bytes:
  with open(path, "rb") as f:
    return f.read()


def analyze_with_gemini(frames: list[dict], prompt: str) -> dict:
  from google import genai
  from google.genai import types

  client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
  contents = [prompt]
  for f in frames:
    contents.append(f"Keyframe at {f['timestamp']}s:")
    contents.append(
        types.Part.from_bytes(
            data=_read_image_bytes(f["path"]), mime_type="image/jpeg"
        )
    )

  for attempt in range(3):
    try:
      resp = client.models.generate_content(
          model="gemini-3.5-flash-lite",
          contents=contents,
          config=types.GenerateContentConfig(
              response_mime_type="application/json",
              response_schema=RecipeOutput,
          ),
      )
      return json.loads(resp.text)
    except Exception as e:
      if "503" in str(e) and attempt < 2:
        print(
            f"[Gemini] 503 high demand, retrying in 5s ({attempt + 1}/3)..."
        )
        time.sleep(5)
        continue
      raise

def analyze_with_bedrock_nova(frames: list[dict], prompt: str) -> dict:
  import boto3

  bedrock = boto3.client("bedrock-runtime", region_name=REGION)
  content = [{"text": prompt}]
  for f in frames:
    content.append({"text": f"Keyframe at {f['timestamp']}s:"})
    content.append(
        {
            "image": {
                "format": "jpeg",
                "source": {"bytes": _read_image_bytes(f["path"])},
            }
        }
    )

  resp = bedrock.converse(
      modelId="amazon.nova-pro-v1:0",
      messages=[{"role": "user", "content": content}],
      inferenceConfig={"temperature": 0.2, "maxTokens": 2048},
  )
  text = resp["output"]["message"]["content"][0]["text"]
  text = (
      text.strip()
      .removeprefix("```json")
      .removeprefix("```")
      .removesuffix("```")
      .strip()
  )
  return json.loads(text)


def analyze_recipe_frames(
    frames: list[dict], transcript: str = "", batch_size: int = 10
) -> dict:
  """Analyzes keyframes using Bedrock Nova Pro (if enabled) or Gemini."""
  mode = "audio_visual" if transcript.strip() else "visual_only"
  prompt = PROMPT_TEMPLATE.format(
      transcript=transcript.strip() or "(None — video is muted)", mode=mode
  )
  selected_frames = frames[:batch_size]

  if USE_BEDROCK:
    print("[Vision] Using Amazon Nova Pro (Bedrock)")
    return analyze_with_bedrock_nova(selected_frames, prompt)

  print("[Vision] Using Gemini (temporary fallback)")
  return analyze_with_gemini(selected_frames, prompt)