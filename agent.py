import json
import os
import cv2
from frame_extractor import extract_keyframes, is_blurry, resize_frame
from vision_analyzer import analyze_recipe_frames


def zoom_frames(
    video_path: str,
    start_sec: float,
    end_sec: float,
    fps_target: float = 2.0,
    output_dir: str = "zoom_frames_out",
) -> list[dict]:
  """
  Agent Tool: Extracts high-FPS burst frames around an ambiguous moment
  (e.g., pouring ghee/sugar or adding elaichi/nuts) for closer inspection.
  """
  os.makedirs(output_dir, exist_ok=True)
  cap = cv2.VideoCapture(video_path)
  if not cap.isOpened():
    return []

  video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
  step = max(1, int(video_fps / fps_target))
  start_frame = int(max(0, start_sec) * video_fps)
  end_frame = int(end_sec * video_fps)

  cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
  results = []
  idx = start_frame

  while idx <= end_frame:
    ret, frame = cap.read()
    if not ret:
      break
    if (idx - start_frame) % step == 0:
      resized = resize_frame(frame, max_width=720)
      if not is_blurry(resized, threshold=60.0):
        ts = round(idx / video_fps, 2)
        out_path = os.path.join(output_dir, f"zoom_{ts}s.jpg")
        cv2.imwrite(out_path, resized, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        results.append({"timestamp": ts, "path": out_path, "motion_score": 99.0})
    idx += 1

  cap.release()
  return results


def run_andaaz_agent(video_path: str, transcript: str = "") -> dict:
  """
  Runs the 3-step self-verifying Andaaz Se agent:
  1. Scout: Extract motion-spike keyframes across the whole video.
  2. Deep Zoom: For any 'Approximate' or 'Unverifiable' steps, zoom in at 2 FPS.
  3. Critic / Honesty Auditor: Produce final recipe + full reasoning trace.
  """
  trace = []

  # STEP 1: SCOUT
  trace.append("🔍 [Scout] Scanning video for sharp motion-spike keyframes...")
  scout_frames = extract_keyframes(video_path, max_frames=12)
  trace.append(
      f"📸 [Scout] Extracted {len(scout_frames)} keyframes across the video."
  )

  draft = analyze_recipe_frames(scout_frames, transcript=transcript)
  dish = draft.get("dish_name", "Unknown Dish")
  steps = draft.get("steps", [])
  trace.append(
      f"🍲 [Scout] Identified dish: '{dish}' ({len(steps)} candidate steps)."
  )

  # STEP 2: DEEP ZOOM ON AMBIGUOUS MOMENTS
  ambiguous_steps = [
      s for s in steps if s.get("evidence_type") in ("Approximate", "Unverifiable")
  ]
  if ambiguous_steps:
    for s in ambiguous_steps[:2]:  # Cap at 2 zooms to keep API calls fast & cheap
      ts = float(s.get("timestamp_sec", 0))
      trace.append(
          f"🔎 [Deep Zoom] Ambiguous quantity for '{s.get('ingredient')}' at"
          f" {ts}s → calling zoom_frames({max(0, ts-2):.1f}s–{ts+2:.1f}s)"
      )
      burst = zoom_frames(video_path, ts - 2.0, ts + 2.0, fps_target=2.0)
      if burst:
        trace.append(
            f"   ↳ Pulled {len(burst)} crisp burst frames for closer inspection."
        )
        refined = analyze_recipe_frames(burst, transcript=transcript, batch_size=8)
        for rs in refined.get("steps", []):
          if rs.get("ingredient", "").lower() == s.get("ingredient", "").lower():
            if rs.get("evidence_type") in ("Explicit", "Visually Counted"):
              trace.append(
                  f"   ✅ [Verified] Upgraded '{s['ingredient']}' →"
                  f" {rs['quantity_estimate']} ({rs['evidence_type']})"
              )
              s.update(rs)
              break
        else:
          trace.append(
              f"   ⚠️ [Critic] Kept '{s['ingredient']}' as"
              f" {s['evidence_type']} (refusing to guess)."
          )
  else:
    trace.append("✅ [Critic] All detected steps already have clear evidence.")

  return {
      "dish_name": dish,
      "mode": "audio_visual" if transcript.strip() else "visual_only",
      "steps": steps,
      "reasoning_trace": trace,
  }


if __name__ == "__main__":
  video_file = "gajarhalwawidaud.mp4"
  if not os.path.exists(video_file):
    print(f"Put your cooking video at '{video_file}' and run: python agent.py")
  else:
    result = run_andaaz_agent(video_file)
    os.makedirs("cache", exist_ok=True)
    with open("cache/latest_result.json", "w", encoding="utf-8") as f:
      json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n=== AGENT REASONING TRACE ===")
    for line in result["reasoning_trace"]:
      print(line)

    print("\n=== STRUCTURED RECIPE ===")
    print(json.dumps(result["steps"], indent=2, ensure_ascii=False))