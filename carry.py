#!/usr/bin/env python3
"""Move one cached Hugging Face model snapshot to an offline machine."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys
import tempfile

BLOCK = 1024 * 1024
FORMAT = "hf-cache-carry/1"


def cache_root():
    home = Path(os.environ.get("HF_HOME", Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface"))
    return Path(os.environ.get("HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", home / "hub")))


def relative_name(value):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError(f"Invalid relative file name {value!r}")
    parts = value.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"Invalid relative file name {value!r}")
    return PurePosixPath(value)


def children(directory):
    """Traverse real directories. Treat every symbolic link as a leaf."""
    for entry in sorted(directory.iterdir()):
        if entry.is_dir() and not entry.is_symlink():
            yield from children(entry)
        else:
            yield entry


def discover(snapshot):
    snapshot = snapshot.resolve(strict=True)
    repo = snapshot.parent.parent
    if snapshot.parent.name != "snapshots" or not repo.name.startswith("models--") or not snapshot.is_dir():
        raise ValueError("Select a model revision directory: models--OWNER--NAME/snapshots/REVISION")
    allowed = (snapshot, repo / "blobs", repo.parent / "blobs")
    files, issues = {}, []
    for item in children(snapshot):
        name = item.relative_to(snapshot).as_posix()
        try:
            relative_name(name)
            target = item.resolve(strict=True)
            if not target.is_file() or not any(root in target.parents for root in allowed):
                raise ValueError("target is outside the snapshot and its blob stores, or is not a regular file")
            files[name] = (target, target.stat().st_size)
        except (OSError, ValueError, RuntimeError) as exc:
            issues.append(f"{name}: {exc}")
    for name, (path, _) in files.items():
        if not name.endswith(".index.json"):
            continue
        try:
            index = json.loads(path.read_bytes())
            if not isinstance(index, dict) or "weight_map" not in index:
                continue
            if not isinstance(index["weight_map"], dict):
                raise ValueError("invalid weight_map")
            missing = set()
            for shard in index["weight_map"].values():
                location = (PurePosixPath(name).parent / relative_name(shard)).as_posix()
                if location not in files:
                    missing.add(location)
            issues.extend(f"{name}: missing shard {s}" for s in sorted(missing))
        except (ValueError, TypeError, UnicodeError) as exc:
            issues.append(f"{name}: {exc}")
    if not files:
        issues.append("snapshot contains no usable files")
    return snapshot, files, issues


def transfer(source, dest=None):
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as stream:
        while chunk := stream.read(BLOCK):
            digest.update(chunk)
            size += len(chunk)
            if dest is not None:
                dest.write(chunk)
    return {"bytes": size, "sha256": digest.hexdigest()}


def pack(snapshot, destination):
    src, files, issues = discover(snapshot)
    if issues:
        raise ValueError("\n".join(issues))
    dest = destination.absolute()
    if src == dest.resolve() or src in dest.resolve().parents:
        raise ValueError("Choose a destination outside the source snapshot")
    if os.path.lexists(dest):
        raise ValueError(f"Destination already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".carry-") as temp:
        staged = Path(temp) / "bundle"
        manifest = {}
        for name, (target, expected_size) in files.items():
            out = staged / "model" / name
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("xb") as stream:
                record = transfer(target, stream)
            if record["bytes"] != expected_size:
                raise ValueError(f"File changed size during export: {name}")
            manifest[name] = record
        payload = {"format": FORMAT, "repository": src.parent.parent.name[8:].replace("--", "/"),
                   "revision": src.name, "files": manifest}
        (staged / "manifest.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        # Concurrent exports may finish in either order: never merge files.
        if os.path.lexists(dest):
            raise ValueError(f"Destination already exists: {dest}")
        staged.rename(dest)
    print(f"Packed {len(files)} files into {dest}")


def verify(bundle):
    model = bundle / "model"
    manifest_path = bundle / "manifest.json"
    if not model.is_dir() or model.is_symlink() or not manifest_path.is_file() or manifest_path.is_symlink():
        raise ValueError("Expected a model directory and a regular manifest.json")
    doc = json.loads(manifest_path.read_bytes())
    if not isinstance(doc, dict) or doc.get("format") != FORMAT or not isinstance(doc.get("files"), dict) or not doc["files"]:
        raise ValueError("Missing or unsupported bundle manifest")
    records = doc["files"]
    for name in records:
        relative_name(name)
    actual = {p.relative_to(model).as_posix(): p for p in children(model)}
    errors = [f"Missing: {n}" for n in sorted(records.keys() - actual.keys())]
    errors += [f"Unexpected: {n}" for n in sorted(actual.keys() - records.keys())]
    for name in sorted(actual.keys() & records.keys()):
        path = actual[name]
        if path.is_symlink() or not path.is_file() or transfer(path) != records[name]:
            errors.append(f"Mismatch: {name}")
    if errors:
        raise ValueError("\n".join(errors))
    print(f"Verified {len(records)} files. Model directory: {model}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ls = sub.add_parser("list", help="list locally cached model revisions")
    ls.add_argument("--cache", type=Path, default=cache_root())
    for name in ("inspect", "pack"):
        op = sub.add_parser(name)
        op.add_argument("snapshot", type=Path)
        if name == "pack":
            op.add_argument("destination", type=Path)
    sub.add_parser("verify").add_argument("bundle", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            cache = args.cache.expanduser()
            if not cache.is_dir():
                raise ValueError(f"Cache directory does not exist: {cache}")
            found = [p for p in sorted(cache.glob("models--*/snapshots/*")) if p.is_dir()]
            print("\n".join(str(p) for p in found) if found else "No model snapshots found")
        elif args.command == "inspect":
            path, files, errors = discover(args.snapshot)
            print(f"{path.name}  |  {len(files)} files  |  {sum(v[1] for v in files.values()):,} bytes to copy")
            if errors:
                raise ValueError("\n".join(errors))
            print("All cached entries and declared weight shards are readable.")
        elif args.command == "pack":
            pack(args.snapshot, args.destination)
        else:
            verify(args.bundle)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"carry: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
