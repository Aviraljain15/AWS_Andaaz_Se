import os
import cv2
import numpy as np


def is_blurry(frame, threshold=80.0):
  """Returns True if a frame is too blurry (low Laplacian variance)."""
  gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
  return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold


def resize_frame(frame, max_width=720):
  """Resizes frame to max_width while preserving aspect ratio."""
  h, w = frame.shape[:2]
  if w <= max_width:
    return frame
  scale = max_width / float(w)
  return cv2.resize(
      frame, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA
  )


def extract_keyframes(
    video_path,
    output_dir="extracted_frames",
    sample_every_sec=0.5,
    motion_threshold=18.0,
    max_frames=20,
    max_width=720,
):
  """
  Extracts sharp keyframes prioritizing high-motion action moments (pouring,
  stirring, adding spices) while capping total frames to keep API calls cheap.
  """
  os.makedirs(output_dir, exist_ok=True)
  cap = cv2.VideoCapture(video_path)
  if not cap.isOpened():
    raise FileNotFoundError(f"Could not open video: {video_path}")

  fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
  frame_step = max(1, int(fps * sample_every_sec))

  prev_gray = None
  candidates = []
  frame_idx = 0

  while True:
    ret, frame = cap.read()
    if not ret:
      break

    if frame_idx % frame_step == 0:
      timestamp = round(frame_idx / fps, 2)
      resized = resize_frame(frame, max_width=max_width)
      gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

      if prev_gray is not None and not is_blurry(resized):
        diff = cv2.absdiff(prev_gray, gray)
        motion_score = float(np.mean(diff))

        if motion_score >= motion_threshold or len(candidates) == 0:
          candidates.append({
              "timestamp": timestamp,
              "frame": resized,
              "motion_score": round(motion_score, 2),
          })

      prev_gray = gray

    frame_idx += 1

  cap.release()

  candidates.sort(key=lambda x: x["motion_score"], reverse=True)
  selected = candidates[:max_frames]
  selected.sort(key=lambda x: x["timestamp"])

  results = []
  for i, item in enumerate(selected):
    out_path = os.path.join(output_dir, f"frame_{i:02d}_{item['timestamp']}s.jpg")
    cv2.imwrite(out_path, item["frame"], [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    results.append({
        "timestamp": item["timestamp"],
        "path": out_path,
        "motion_score": item["motion_score"],
    })

  return results