"""Restore local-only research material. Only known, hash-matched files are written."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def restore(archive, manifest, *, skip_archives=False):
    with zipfile.ZipFile(archive) as source:
        members = [x.filename for x in source.infolist() if not x.is_dir()]
        if skip_archives:
            # Older local packages also contain optional tarballs. Never extract them.
            members = [name for name in members if not name.endswith(".tgz")]
        if len(members) != len(manifest) or set(members) != set(manifest):
            raise ValueError(f"Archive contents differ from the manifest for {archive}")
        for name, expected in manifest.items():
            dest = ROOT / name
            if not dest.resolve().is_relative_to(ROOT) or dest.is_symlink():
                raise ValueError(f"Unexpected target {name}")
            if dest.exists():
                if hashlib.sha256(dest.read_bytes()).hexdigest() != expected:
                    raise FileExistsError(
                        f"Refusing to overwrite a different file: {dest}"
                    )
                continue
            data = source.read(name)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"File checksum mismatch for {name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as out:
                out.write(data)
    print(f"Verified {len(manifest):,} files from {archive}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--images", type=Path)
    args = parser.parse_args()
    if not (args.evidence or args.images):
        parser.error("Provide --images and/or --evidence")
    if args.evidence:
        restore(
            args.evidence,
            json.loads((ROOT / "configs/local-evidence.json").read_text()),
            skip_archives=True,
        )
    if args.images:
        pairs = (
            line.split("  ", 1)
            for line in (ROOT / "data/images.sha256")
            .read_text(encoding="utf8")
            .splitlines()
        )
        restore(args.images, {"images/" + name: digest for digest, name in pairs})
