"""Pack the pairs, the code and the extra requirements into one zip to upload as a Kaggle dataset."""

import argparse
import zipfile
from pathlib import Path

from src.config import KAGGLE_BUNDLE_PATH, KAGGLE_REQUIREMENTS, PAIRS_DIR, ROOT


def bundle_files() -> dict[str, Path]:
    """Archive name of every file to pack."""
    files = {f"pairs/{split}.jsonl": PAIRS_DIR / f"{split}.jsonl" for split in ("train", "val", "test")}
    files |= {f"src/{path.name}": path for path in sorted((ROOT / "src").glob("*.py"))}
    missing = [str(path) for path in files.values() if not path.exists()]
    if missing:
        raise SystemExit(f"missing files, run src.build_dataset first: {missing}")
    return files


def main(force: bool) -> None:
    """Write the bundle, unless it is newer than all its sources."""
    files = bundle_files()
    newest = max(path.stat().st_mtime for path in files.values())
    if KAGGLE_BUNDLE_PATH.exists() and KAGGLE_BUNDLE_PATH.stat().st_mtime > newest and not force:
        print(f"{KAGGLE_BUNDLE_PATH.name} is up to date, skipping (use --force to rebuild)")
        return
    with zipfile.ZipFile(KAGGLE_BUNDLE_PATH, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, path in files.items():
            archive.write(path, name)
        archive.writestr("requirements_kaggle.txt", "\n".join(KAGGLE_REQUIREMENTS) + "\n")
    size = KAGGLE_BUNDLE_PATH.stat().st_size / 1e6
    print(f"{KAGGLE_BUNDLE_PATH.name}: {len(files) + 1} files, {size:.1f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="rebuild even if the bundle is up to date")
    main(parser.parse_args().force)
