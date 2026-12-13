#!/usr/bin/env python3
"""Generate Unicode 16 category and NFC tables from official UCD files.

Usage: python3 tools/generate_unicode_tables.py /path/to/ucd16
"""
import sys
from pathlib import Path


def parse_ucd(ucd: Path):
    rows = []
    for line in (ucd / "UnicodeData.txt").read_text().splitlines():
        rows.append(line.split(";"))
    cats = {}
    ccc = {}
    decomp = {}
    i = 0
    while i < len(rows):
        f = rows[i]
        cp = int(f[0], 16)
        if f[1].endswith(", First>"):
            end = int(rows[i + 1][0], 16)
            cps = range(cp, end + 1)
            i += 2
        else:
            cps = (cp,)
            i += 1
        for x in cps:
            cats[x] = f[2]
            ccc[x] = int(f[3])
            if f[5] and not f[5].startswith("<"):
                decomp[x] = [int(y, 16) for y in f[5].split()]

    exclusions = set()
    for line in (ucd / "CompositionExclusions.txt").read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            exclusions.add(int(line.split()[0], 16))

    compositions = {}
    for cp, mapping in decomp.items():
        if len(mapping) == 2 and cp not in exclusions:
            compositions[tuple(mapping)] = cp
    return cats, ccc, decomp, compositions


def ranges(cps):
    values = sorted(cps)
    if not values:
        return []
    out = []
    lo = hi = values[0]
    for cp in values[1:]:
        if cp == hi + 1:
            hi = cp
        else:
            out.append((lo, hi))
            lo = hi = cp
    out.append((lo, hi))
    return out


def write_category_tables(cats, out: Path):
    letters = [cp for cp, cat in cats.items() if cat.startswith("L")]
    numbers = [cp for cp, cat in cats.items() if cat.startswith("N")]
    with out.open("w") as f:
        f.write("// Unicode 16.0 general-category range tables used by the byte-level BPE\n")
        f.write("// pre-tokenizer. Generated from the official Unicode Character Database by\n")
        f.write("// tools/generate_unicode_tables.py. Ranges are inclusive and sorted.\n")
        for name, cps in (("letter", letters), ("number", numbers)):
            f.write(f"pub const {name}_ranges = [_]struct {{ lo: u21, hi: u21 }}{{\n")
            for lo, hi in ranges(cps):
                f.write(f"    .{{ .lo = 0x{lo:x}, .hi = 0x{hi:x} }},\n")
            f.write("};\n\n")


def write_nfc_tables(ccc, decomp, compositions, out: Path):
    flat = []
    dentries = []
    for cp, mapping in sorted(decomp.items()):
        dentries.append((cp, len(flat), len(mapping)))
        flat.extend(mapping)
    centries = sorted(((a << 21) | b, cp) for (a, b), cp in compositions.items())
    ccc_entries = sorted((cp, v) for cp, v in ccc.items() if v)
    with out.open("w") as f:
        f.write("// Unicode 16.0 canonical normalization tables. Generated from the official\n")
        f.write("// Unicode Character Database by tools/generate_unicode_tables.py.\n")
        f.write("pub const DecompEntry = struct { cp: u21, offset: u32, len: u8 };\n")
        f.write("pub const ComposeEntry = struct { key: u64, cp: u21 };\n")
        f.write("pub const CccEntry = struct { cp: u21, ccc: u8 };\n\n")
        f.write("pub const decomp_entries = [_]DecompEntry{\n")
        for cp, off, ln in dentries:
            f.write(f"    .{{ .cp = 0x{cp:x}, .offset = {off}, .len = {ln} }},\n")
        f.write("};\n\n")
        f.write("pub const decomp_data = [_]u21{\n")
        for cp in flat:
            f.write(f"0x{cp:x},")
        f.write("\n};\n\n")
        f.write("pub const compose_entries = [_]ComposeEntry{\n")
        for key, cp in centries:
            f.write(f"    .{{ .key = {key}, .cp = 0x{cp:x} }},\n")
        f.write("};\n\n")
        f.write("pub const ccc_entries = [_]CccEntry{\n")
        for cp, v in ccc_entries:
            f.write(f"    .{{ .cp = 0x{cp:x}, .ccc = {v} }},\n")
        f.write("};\n")


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    ucd = Path(sys.argv[1])
    root = Path(__file__).resolve().parents[1]
    cats, ccc, decomp, compositions = parse_ucd(ucd)
    write_category_tables(cats, root / "src/tokenizer/unicode_tables.zig")
    write_nfc_tables(ccc, decomp, compositions, root / "src/tokenizer/unicode_nfc_tables.zig")


if __name__ == "__main__":
    main()
