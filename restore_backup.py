"""Verify the tracked public backup and restore compressed files on request."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_file(root, entry, restore):
    path = root / entry["path"]
    if "stored_parts" in entry:
        parts = []
        for info in entry["stored_parts"]:
            data = (root / info["path"]).read_bytes()
            if len(data) != info["bytes"] or sha(data) != info["sha256"]:
                raise ValueError(f"Archive part differs from the manifest: {info['path']}")
            parts.append(data)
        encoded = b"".join(parts)
    else:
        encoded = (root / entry["stored_path"]).read_bytes()
    if sha(encoded) != entry["stored_sha256"]:
        raise ValueError(f"Stored file differs from the manifest: {entry['stored_path']}")
    data = gzip.decompress(encoded) if entry["stored_path"].endswith(".gz") else encoded
    if len(data) != entry["bytes"] or sha(data) != entry["sha256"]:
        raise ValueError(f"Restored file differs from the manifest: {entry['path']}")
    if restore and path != root / entry["stored_path"]:
        if path.exists():
            if sha(path.read_bytes()) != entry["sha256"]:
                raise ValueError(f"Existing file differs from the backup: {entry['path']}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore", action="store_true", help="write verified uncompressed files")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    index = json.loads((root / "BACKUP_MANIFEST.json").read_text())
    for entry in index["files"]:
        verify_file(root, entry, args.restore)
    print(f"Verified {len(index['files'])} archived files")


if __name__ == "__main__":
    main()
