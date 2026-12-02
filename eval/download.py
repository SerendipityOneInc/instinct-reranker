"""Download verified first-stage pools from the public evaluation dataset."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import tarfile
import tempfile

REPO = "srpone/zoowork-instinct-reranker-eval"


def safe_path(name):
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or ".." in path.parts or "\\" in name
            or PureWindowsPath(name).drive):
        raise ValueError(f"Unsafe archive path: {name!r}")
    return path


def safe_extract(archive, destination, expected_root=None):
    """Extract a TarFile, including streaming tarfiles; refuse links/devices.

    Resolve every destination to also reject escapes through existing symlinks.
    Callers extract into a fresh staging directory before publishing a set.
    """
    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=True)
    for member in archive:
        path = safe_path(member.name)
        if expected_root and (not path.parts or path.parts[0] != expected_root):
            raise ValueError(f"Archive must contain only {expected_root}/")
        target = (root / str(path)).resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"Archive escapes destination: {member.name}")
        if member.isdir():
            target.mkdir(parents=True, exist_ok=True)
        elif member.isfile():
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
        else:
            raise ValueError(f"Unsupported archive entry: {member.name}")


def selected_rows(manifest, families=None, sets=None):
    families, sets = set(families or []), set(sets or [])
    rows = [r for r in manifest if (not families or r["family"] in families)
            and (not sets or r["set"] in sets or f'{r["family"]}/{r["set"]}' in sets)]
    if not rows:
        raise ValueError("No manifest entries match the requested filters")
    known_families = {r["family"] for r in manifest}
    if families - known_families:
        raise ValueError(f"Unknown families: {sorted(families - known_families)}")
    known_sets = {r["set"] for r in rows} | {f'{r["family"]}/{r["set"]}' for r in rows}
    if sets - known_sets:
        raise ValueError(f"Unknown sets within selected families: {sorted(sets - known_sets)}")
    return rows


def download(out, families=None, sets=None):
    from huggingface_hub import hf_hub_download
    import zstandard

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / ".cache"
    manifest_path = hf_hub_download(REPO, "manifest.jsonl", repo_type="dataset", cache_dir=cache)
    shutil.copyfile(manifest_path, out / "manifest.jsonl")
    manifest = [json.loads(line) for line in Path(manifest_path).read_text(encoding="utf-8").splitlines() if line]
    rows = selected_rows(manifest, families, sets)
    for row in rows:
        family, name = row["family"], row["set"]
        for part in (family, name):
            if len(safe_path(part).parts) != 1 or part in (".", ".."):
                raise ValueError(f"Invalid family/set: {part!r}")
        expected_path = f"{family}/{name}.tar.zst"
        if row["path"] != expected_path:
            raise ValueError(f"Unexpected manifest archive path: {row['path']}")
        packed = Path(hf_hub_download(REPO, expected_path, repo_type="dataset", cache_dir=cache))
        digest = hashlib.sha256()
        with packed.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest().lower() != row["sha256"].lower():
            raise ValueError(f"SHA256 mismatch: {expected_path}")
        parent = out / family
        parent.mkdir(parents=True, exist_ok=True)
        destination = parent / name
        # Re-extract verified archives on rerun; refuse to overwrite local files.
        marker = destination / ".archive.sha256"
        if marker.is_file() and marker.read_text().strip() == row["sha256"]:
            print(f"Verified, already extracted: {family}/{name}")
            continue
        if destination.exists():
            raise FileExistsError(f"Remove or move unverified destination before extracting: {destination}")
        with tempfile.TemporaryDirectory(prefix=".extract-", dir=parent) as staging:
            with packed.open("rb") as source, zstandard.ZstdDecompressor().stream_reader(source) as reader:
                with tarfile.open(fileobj=reader, mode="r|") as archive:
                    safe_extract(archive, staging, expected_root=name)
            extracted = Path(staging) / name
            if not extracted.is_dir():
                raise ValueError(f"Missing archive root {name}")
            for required in ("corpus.jsonl", "queries.jsonl", "run.trec", "meta.json"):
                if not (extracted / required).is_file():
                    raise ValueError(f"Missing {required} in {expected_path}")
            (extracted / ".archive.sha256").write_text(row["sha256"] + "\n")
            extracted.rename(destination)
        print(f"Extracted: {family}/{name}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", help="space-separated family names")
    parser.add_argument("--sets", nargs="+", help="set names or family/set names")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    download(args.out, args.families, args.sets)


if __name__ == "__main__":
    main()
