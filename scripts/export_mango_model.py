"""Package trained mango weights with hashes for MANGO_MODEL_DIR."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Folder of .pth seed weights")
    parser.add_argument("--output", type=Path, required=True, help="New folder to create")
    parser.add_argument("--floor", type=float, required=True, help="Frozen confidence floor")
    args = parser.parse_args()
    sources = sorted(args.weights.glob("*.pth"))
    if not sources:
        parser.error(f"No .pth files in {args.weights}")
    args.output.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for source in sources:
        target = args.output / source.name
        shutil.copyfile(source, target)
        hashes[source.name] = hashlib.sha256(target.read_bytes()).hexdigest()
    combined = hashlib.sha256("".join(hashes.values()).encode()).hexdigest()[:8]
    manifest = {
        "version": f"mango-abc-dinov2s-x{len(hashes)}-{combined}",
        "confidenceFloor": args.floor,
        "weightsSha256": hashes,
        "fieldAccuracyVerified": False,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
