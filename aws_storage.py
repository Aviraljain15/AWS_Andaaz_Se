#!/usr/bin/env python3
"""
aws_storage.py  --  Andaaz Se: Amazon S3 bundle storage (Built on AWS)

Uploads the 4 artifacts of a run (source video, telemetry JSON, chef JSON,
HTML booklet) to Amazon S3 and returns presigned GET URLs.

Config (environment or .env):
    AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION (default ap-south-1), S3_BUCKET_NAME

Never raises on missing credentials/bucket/network: returns a dict with
status in {"ok", "partial", "skipped", "error"} and a human-readable message.

CLI test:
    python aws_storage.py --video gajarhalwawidaud.mp4 --recipe gajar_recipe.json \
        --chef-json gajar_chef_booklet.json --html gajar_booklet.html
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple

DEFAULT_REGION = "ap-south-1"
MAX_PRESIGN_SEC = 7 * 24 * 3600  # SigV4 hard limit


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def _parse_env_file(path: Path) -> dict:
    out: dict = {}
    try:
        for raw in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.lower().startswith("export "):
                line = line[7:]
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    return out


def get_config() -> dict:
    """Environment variables win; .env fills in whatever is missing."""
    keys = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION", "S3_BUCKET_NAME")
    cfg = {k: os.environ.get(k) for k in keys}
    if not all(cfg.values()):
        for candidate in (Path.cwd() / ".env", Path(__file__).resolve().parent / ".env"):
            if candidate.exists():
                env = _parse_env_file(candidate)
                for k in keys:
                    if not cfg.get(k) and env.get(k):
                        cfg[k] = env[k]
    cfg["AWS_REGION"] = cfg.get("AWS_REGION") or DEFAULT_REGION
    return cfg


def check_config() -> Tuple[bool, str]:
    """(is_configured, message) without touching the network."""
    cfg = get_config()
    missing = [k for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "S3_BUCKET_NAME") if not cfg.get(k)]
    try:
        import boto3  # noqa: F401
    except ImportError:
        return False, "boto3 is not installed (pip install boto3)."
    if missing:
        return False, "AWS not configured. Missing: " + ", ".join(missing)
    return True, f"AWS configured: bucket '{cfg['S3_BUCKET_NAME']}' in {cfg['AWS_REGION']}."


# --------------------------------------------------------------------------- #
# Upload
# --------------------------------------------------------------------------- #
def _result(status: str, message: str, **extra) -> dict:
    base = {
        "status": status,
        "message": message,
        "bucket": None,
        "region": None,
        "key_prefix": None,
        "expires_in": None,
        "files": {},
        "urls": {},
        "errors": [],
    }
    base.update(extra)
    return base


def upload_booklet_bundle(
    video_path: Optional[str],
    recipe_json_path: str,
    chef_json_path: str,
    booklet_html_path: str,
    prefix: str = "andaaz-se",
    expires_in: int = 86400,
) -> dict:
    """Upload the 4 artifacts and return presigned GET URLs.

    Returns a dict:
      status      : "ok" | "partial" | "skipped" | "error"
      message     : human-readable summary
      bucket, region, key_prefix, expires_in
      files       : {name: {key, content_type, size_bytes, url}}
      urls        : {"video": url, "recipe": url, "chef": url, "html": url}  (only uploaded ones)
      errors      : list of per-file error strings
    """
    configured, msg = check_config()
    if not configured:
        return _result("skipped", msg)

    cfg = get_config()
    bucket, region = cfg["S3_BUCKET_NAME"], cfg["AWS_REGION"]
    expires_in = max(60, min(int(expires_in), MAX_PRESIGN_SEC))

    try:
        import boto3
        from botocore.config import Config
        from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError
    except ImportError:
        return _result("skipped", "boto3 is not installed (pip install boto3).")

    try:
        s3 = boto3.client(
            "s3",
            region_name=region,
            aws_access_key_id=cfg["AWS_ACCESS_KEY_ID"],
            aws_secret_access_key=cfg["AWS_SECRET_ACCESS_KEY"],
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "virtual"},
                retries={"max_attempts": 3, "mode": "standard"},
            ),
        )
    except Exception as exc:  # noqa: BLE001
        return _result("error", f"Could not create S3 client: {exc}")

    # Unique, readable run folder: <prefix>/<UTC stamp>_<recipe stem>/
    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", Path(recipe_json_path).stem).strip("-") or "run"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    key_prefix = f"{prefix.strip('/')}/{stamp}_{stem}/"

    artifacts = [
        ("video", video_path, "video/mp4"),
        ("recipe", recipe_json_path, "application/json"),
        ("chef", chef_json_path, "application/json"),
        ("html", booklet_html_path, "text/html"),
    ]

    out = _result(
        "ok", "", bucket=bucket, region=region, key_prefix=key_prefix, expires_in=expires_in
    )
    uploaded = 0

    for name, path, ctype in artifacts:
        if not path:
            out["errors"].append(f"{name}: no path given, skipped")
            continue
        p = Path(path)
        if not p.is_file():
            out["errors"].append(f"{name}: file not found ({p})")
            continue
        key = key_prefix + p.name
        try:
            s3.upload_file(str(p), bucket, key, ExtraArgs={"ContentType": ctype})
            params = {"Bucket": bucket, "Key": key}
            if name == "html":
                params["ResponseContentType"] = "text/html"
                params["ResponseContentDisposition"] = "inline"
            url = s3.generate_presigned_url("get_object", Params=params, ExpiresIn=expires_in)
            out["files"][name] = {
                "key": key,
                "content_type": ctype,
                "size_bytes": p.stat().st_size,
                "url": url,
            }
            out["urls"][name] = url
            uploaded += 1
        except NoCredentialsError:
            out["errors"].append(f"{name}: AWS credentials rejected or missing")
            break
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "ClientError")
            hint = {
                "NoSuchBucket": f"bucket '{bucket}' does not exist",
                "AccessDenied": "IAM user lacks s3:PutObject / s3:GetObject on this bucket",
                "InvalidAccessKeyId": "AWS_ACCESS_KEY_ID is invalid",
                "SignatureDoesNotMatch": "AWS_SECRET_ACCESS_KEY is wrong",
                "AuthorizationHeaderMalformed": f"bucket is not in region {region}",
                "PermanentRedirect": f"bucket is not in region {region}",
            }.get(code, str(exc))
            out["errors"].append(f"{name}: {code} - {hint}")
            if code in ("NoSuchBucket", "InvalidAccessKeyId", "SignatureDoesNotMatch", "AccessDenied"):
                break  # same failure would repeat for every file
        except (BotoCoreError, OSError) as exc:
            out["errors"].append(f"{name}: {type(exc).__name__} - {exc}")

    if uploaded == 0:
        out["status"] = "error"
        out["message"] = "Nothing was uploaded to S3. " + "; ".join(out["errors"])
    elif out["errors"]:
        out["status"] = "partial"
        out["message"] = f"Uploaded {uploaded}/4 artifacts to s3://{bucket}/{key_prefix}. " + "; ".join(out["errors"])
    else:
        out["message"] = f"Uploaded {uploaded}/4 artifacts to s3://{bucket}/{key_prefix}"
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Andaaz Se: upload booklet bundle to Amazon S3")
    ap.add_argument("--video", default=None)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--chef-json", required=True)
    ap.add_argument("--html", required=True)
    ap.add_argument("--prefix", default="andaaz-se")
    ap.add_argument("--expires-in", type=int, default=86400)
    args = ap.parse_args()

    res = upload_booklet_bundle(args.video, args.recipe, args.chef_json, args.html, args.prefix, args.expires_in)
    print(f"[S3] status : {res['status']}")
    print(f"[S3] message: {res['message']}")
    if res["bucket"]:
        print(f"[S3] bucket : {res['bucket']} ({res['region']})  prefix: {res['key_prefix']}")
    for name, info in res["files"].items():
        print(f"\n  {name:<7} s3://{res['bucket']}/{info['key']}  ({info['size_bytes']:,} bytes, {info['content_type']})")
        print(f"          {info['url']}")
    if res["urls"]:
        print(f"\n[S3] Presigned URLs valid for {res['expires_in']}s.")
    sys.exit(0 if res["status"] in ("ok", "partial") else 1)


if __name__ == "__main__":
    main()
