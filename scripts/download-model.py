r"""
download-model.py - Download a GGUF model directly into D:\REX_VoiceAgent\ai-service\models\

Reads defaults from root .env (AI_MODEL_DIR, AI_MODEL) so models are always
saved onto D: rather than C:\Users\<user>\.cache. Uses atomic .part streaming.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

from dotenv import load_dotenv
import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env", override=False)

DEFAULT_REPO = "Qwen/Qwen2.5-3B-Instruct-GGUF"
DEFAULT_FILENAME = "qwen2.5-3b-instruct-q4_k_m.gguf"


def download_gguf(url: str, destination: Path, force: bool = False) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 100_000_000 and not force:
        print(f"Model already exists ({destination.stat().st_size / (1024 ** 3):.2f} GiB): {destination}")
        return destination

    temp_part = destination.with_suffix(destination.suffix + ".part")
    started = time.perf_counter()
    downloaded = 0
    last_report = 0

    print(f"Downloading -> {destination}")
    print(f"Source URL  -> {url}")

    with httpx.stream("GET", url, follow_redirects=True, timeout=httpx.Timeout(30.0, read=120.0)) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length") or 0)
        with temp_part.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                fh.write(chunk)
                downloaded += len(chunk)
                if total and downloaded - last_report >= 50 * 1024 * 1024:
                    pct = (downloaded / total) * 100.0
                    elapsed = max(0.1, time.perf_counter() - started)
                    mb_s = (downloaded / (1024 * 1024)) / elapsed
                    print(f"  {pct:5.1f}% ({downloaded / (1024 ** 2):.0f} / {total / (1024 ** 2):.0f} MiB) @ {mb_s:.1f} MB/s", flush=True)
                    last_report = downloaded

    temp_part.replace(destination)
    elapsed = time.perf_counter() - started
    print(f"Download complete in {elapsed:.1f}s -> {destination} ({destination.stat().st_size / (1024 ** 2):.1f} MiB)")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description="Download GGUF model to ai-service/models on D:")
    parser.add_argument("--repo", default=os.getenv("HF_MODEL_REPO", DEFAULT_REPO))
    parser.add_argument("--file", default=os.getenv("AI_MODEL", DEFAULT_FILENAME))
    parser.add_argument("--dir", default=os.getenv("AI_MODEL_DIR", str(ROOT_DIR / "ai-service" / "models")))
    parser.add_argument("--force", action="store_true", help="Re-download even if file already exists")
    args = parser.parse_args()

    filename = Path(args.file).name
    model_dir = Path(args.dir)
    if not model_dir.is_absolute():
        model_dir = (ROOT_DIR / model_dir).resolve()

    dest = model_dir / filename
    url = f"https://huggingface.co/{args.repo}/resolve/main/{filename}"
    try:
        download_gguf(url, dest, force=args.force)
        return 0
    except Exception as exc:
        print(f"ERROR downloading model: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
