"""Validate a private dataset manifest before training. No media or ML imports."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import re


def validate(rows):
    counts = Counter()
    owners = {}
    problems = set()
    for number, row in enumerate(rows, 2):
        split, source, digest = ((row.get(k) or "").strip() for k in ("split", "source_id", "sha256"))
        if split not in {"train", "valid", "test"} or not source or not re.fullmatch("[a-fA-F0-9]{64}", digest):
            raise ValueError(f"Invalid split, source_id or sha256 in row {number}")
        counts[split] += 1
        for field, key in (("source_id", source.casefold()), ("sha256", digest.lower())):
            prior = owners.setdefault((field, key), (split, number))
            if prior[0] != split:
                problems.add(f"{field} shared across {prior[0]} and {split} (first row {prior[1]})")
    for name in ("train", "valid", "test"):
        if not counts[name]:
            problems.add(f"missing {name} split")
    if problems:
        raise ValueError("\n".join(sorted(problems)))
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
            print(validate(csv.DictReader(stream)))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
