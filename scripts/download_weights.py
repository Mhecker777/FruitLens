"""Download frozen model weights from weights_url if missing locally and verify SHA-256."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts._common import setup_logging  # noqa: E402
from src.core.config import DEFAULT_INFERENCE_CONFIG_PATH, load_inference_config  # noqa: E402
from src.ml.detector import compute_sha256  # noqa: E402


def download_weights_file(url: str, dest_path: Path, timeout_s: float = 120.0) -> None:
    """Stream-download weights to a temporary file then move atomically."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    try:
        with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                with tmp_path.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        fh.write(chunk)
        tmp_path.replace(dest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download FruitLens model weights if absent and verify SHA-256."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_INFERENCE_CONFIG_PATH)
    parser.add_argument("--url", default=None, help="Override weights_url from config.")
    parser.add_argument("--force", action="store_true", help="Force re-download even if present.")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(args.verbose)
    cfg = load_inference_config(args.config)

    dest = cfg.resolve_weights_path()
    expected_sha = cfg.model.weights_sha256.strip().lower()
    url = (args.url or cfg.model.weights_url).strip()

    if dest.exists() and not args.force:
        actual_sha = compute_sha256(dest).lower()
        if expected_sha and actual_sha != expected_sha:
            logger.error(
                "Local weights SHA-256 mismatch at %s: expected %s, got %s",
                dest,
                expected_sha,
                actual_sha,
            )
            return 1
        logger.info("Weights already present and verified: %s (sha256=%s)", dest, actual_sha)
        return 0

    if not url:
        logger.error("Weights missing at %s and weights_url is empty.", dest)
        return 1

    logger.info("Downloading weights from %s -> %s", url, dest)
    download_weights_file(url, dest)
    actual_sha = compute_sha256(dest).lower()

    if expected_sha and actual_sha != expected_sha:
        dest.unlink(missing_ok=True)
        logger.error(
            "Downloaded weights SHA-256 mismatch: expected %s, got %s. File deleted.",
            expected_sha,
            actual_sha,
        )
        return 1

    logger.info("Weights downloaded and verified: %s (sha256=%s)", dest, actual_sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
