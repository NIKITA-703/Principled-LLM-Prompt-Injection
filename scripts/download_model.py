"""Download an original, revision-pinned snapshot; verify weight SHA-256."""

import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "models" / "Qwen3-1.7B"
MANIFEST = ROOT / "model-manifest.json"
REPO = "Qwen/Qwen3-1.7B"


def main() -> None:
    """Download one revision and verify its file sizes and LFS hashes."""
    revision = "main"
    if MANIFEST.exists():
        revision = json.loads(MANIFEST.read_text(encoding="utf-8"))["revision"]
    info = HfApi().model_info(REPO, revision=revision, files_metadata=True)
    files = [
        {
            "name": f.rfilename,
            "size": f.size,
            "sha256": f.lfs.sha256 if f.lfs else None,
        }
        for f in info.siblings
    ]
    manifest = {
        "repo_id": REPO,
        "revision": info.sha,
        "files": files,
        "verified": False,
    }
    MANIFEST.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Downloading {REPO}@{info.sha} to {DEST}", flush=True)
    snapshot_download(REPO, revision=info.sha, local_dir=DEST)
    for entry in files:
        path = DEST / entry["name"]
        if not path.is_file() or path.stat().st_size != entry["size"]:
            raise RuntimeError(f"Missing or incorrect size: {path}")
        if entry["sha256"]:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != entry["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch: {path}")
    manifest["verified"] = True
    MANIFEST.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "Verified all file sizes and published LFS SHA-256 checksums.",
        flush=True,
    )


if __name__ == "__main__":
    main()
