"""Download a pinned subset of the authors' repository, or only verify local copies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.request import urlopen

REVISION = "397a556db8a7febe79e03d2b9d8937873bc4d061"
BASE = f"https://raw.githubusercontent.com/Xhu666/dual-sigma-interleaved-generation/{REVISION}/"
FILES = json.loads(Path(__file__).with_name("manifest.json").read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def obtain(root, name, check):
    path = root / name
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"Unexpected destination {path}")
    meta = FILES[name]
    if path.exists():
        if not path.is_file() or digest(path) != meta["sha256"]:
            raise ValueError(f"Existing file differs, left untouched: {path}")
        return "checked"
    if check:
        raise FileNotFoundError(path)
    for attempt in range(3):
        try:
            with urlopen(BASE + name, timeout=90) as response:
                data = response.read(meta["size"] + 1)
            if len(data) != meta["size"] or hashlib.sha256(data).hexdigest() != meta["sha256"]:
                raise ValueError(f"Checksum mismatch for {name}")
            break
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as out:
        out.write(data)
    return "fetched"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path, help="Path to a new project directory, or an existing matching copy")
    parser.add_argument("--main", action="store_true", help="Also get selected 3.16M weights and archival results")
    parser.add_argument("--train", action="store_true", help="Also get all 100,000 training examples")
    parser.add_argument("--check", action="store_true", help="Verify files locally only, with no network requests")
    args = parser.parse_args()
    root = args.dest.resolve()
    groups = {"all"}
    if args.main:
        groups.add("main")
    if args.train:
        groups.add("train")
    names = [name for name, m in FILES.items() if m["set"] in groups]
    errors = []
    with ThreadPoolExecutor(4) as pool:
        jobs = {name: pool.submit(obtain, root, name, args.check) for name in names}
        for name, job in jobs.items():
            try:
                print(job.result(), name, flush=True)
            except Exception as exc:
                errors.append(f"{name}  {exc}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"{len(names)} SHA-256 checks passed. Project root: {root}")


if __name__ == "__main__":
    main()
