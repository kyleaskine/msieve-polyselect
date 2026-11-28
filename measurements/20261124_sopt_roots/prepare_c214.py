#!/usr/bin/env python3
"""Prepare the ordered C214 replay input from the repository root."""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile


def main():
    sources = (
        (Path("runs/c214/import/hits.poly"), 2_074_991),
        (Path("runs/c214_band/import/hits.poly"), 1_509_472),
    )
    destination = Path("build/c214-root-recovery/union.hits.poly")
    expected_hash = "6e85dcc716cab683fdaa814fa5eea1ec253e226ede7148375db4e3ede8610202"
    destination.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    digest = sha256()
    with NamedTemporaryFile(dir=destination.parent, delete=False) as target:
        temporary = Path(target.name)
        try:
            for source, expected_count in sources:
                record = bytearray()
                count = 0
                with source.open("rb") as hits:
                    for line in hits:
                        record.extend(line)
                        if line != b"\n":
                            continue
                        count += 1
                        key = sha256(record).digest()
                        if key not in seen:
                            seen.add(key)
                            target.write(record)
                            digest.update(record)
                        record.clear()
                if record or count != expected_count:
                    raise ValueError(f"{source}: expected {expected_count:,} complete records, got {count:,}")
            actual_hash = digest.hexdigest()
            if len(seen) != 3_570_576 or actual_hash != expected_hash:
                raise ValueError(f"union: {len(seen):,} records, SHA-256 {actual_hash}")
            target.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"{destination}: {len(seen):,} records, SHA-256 {actual_hash}")


if __name__ == "__main__":
    main()
