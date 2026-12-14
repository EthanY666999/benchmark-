"""Resolve original FEVER sentence IDs from checksum-verified archive members."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import re
import struct
import subprocess
import unicodedata
import zlib

from select_items import LABELS, NEI, SOURCES, STAGE, ablate, claim_key, item, jsonl, rank, old_claims, write_once, write_rows


ARCHIVE = "https://fever.ai/download/fever/wiki-pages.zip"
ARCHIVE_SIZE = 1713485474


def names_and_offsets():
    raw = (SOURCES / "fever-zip-tail.bin").read_bytes()
    end = raw.rindex(b"PK\x05\x06")
    _, _, _, _, count, size, offset, _ = struct.unpack_from("<4s4H2LH", raw, end)
    index = offset - (ARCHIVE_SIZE - len(raw))
    if index < 0 or index + size != end:
        raise ValueError("The saved suffix does not contain the official archive directory")
    entries = []
    for _ in range(count):
        record = struct.unpack_from("<4s6H3I5H2I", raw, index)
        if record[0] != b"PK\x01\x02":
            raise ValueError("Malformed official ZIP directory")
        name = raw[index+46:index+46+record[10]].decode()
        index += 46 + sum(record[10:13])
        if re.fullmatch(r"wiki-pages/wiki-\d+\.jsonl", name):
            entries.append((name, record[7], record[8], record[9], record[16]))
    return sorted(entries)


def page_id(value):
    return unicodedata.normalize("NFD", value)


def zip_member(entry):
    name, crc, comp, size, start = entry
    end = min(ARCHIVE_SIZE - 1, start + comp + 2048)
    expected = f"bytes {start}-{end}/{ARCHIVE_SIZE}".encode()
    for _ in range(3):
        response = subprocess.run(["curl", "-fLsS", "--connect-timeout", "8", "--max-time", "75",
                                   "-D", "-", "-r", f"{start}-{end}", ARCHIVE], capture_output=True)
        if response.returncode or expected not in response.stdout[:2048]:
            continue
        body = response.stdout[-(end-start+1):]
        header = struct.unpack_from("<4s5H3I2H", body)
        if header[0] != b"PK\x03\x04" or header[3] != 8:
            raise ValueError(f"Unexpected archive member header {name}")
        pos = 30 + header[-2] + header[-1]
        if body[30:30+header[-2]].decode() != name:
            raise ValueError(f"Official archive member name mismatch {name}")
        result = zlib.decompress(body[pos:pos+comp], wbits=-15)
        if len(result) == size and zlib.crc32(result) == crc:
            return result
    raise ValueError(f"Could not verify canonical FEVER archive member {name}")


def read_pages(entry, wanted):
    raw = zip_member(entry)
    selected = {}
    for line in raw.split(b"\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        if page_id(row["id"]) not in wanted:
            continue
        lines = {}
        for text in row["lines"].splitlines():
            parts = text.split("\t")
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].strip():
                lines[int(parts[0])] = parts[1].strip()
        selected[page_id(row["id"])] = (lines, entry[0])
    return selected, {"member": entry[0], "crc32": f"{entry[1]:08x}", "sha256": sha256(raw).hexdigest()}


def material(raw, pages):
    groups = [sorted({(page_id(name), number) for _, _, name, number in group if name is not None})
              for group in raw["evidence"]]
    available = [group for group in groups if group and all(name in pages and n in pages[name][0] for name, n in group)]
    for group in sorted(available, key=lambda group: (len(group), group)):
        context = set(group)
        for name, n in group:
            context.update((name, i) for i in (n - 2, n - 1, n + 1, n + 2) if i in pages[name][0])
        keys = sorted(context)
        pos = {key: i for i, key in enumerate(keys)}
        complete = [[pos[key] for key in evidence_set] for evidence_set in available if set(evidence_set) <= context]
        lines = [f"[{name.replace('_', ' ')}] {pages[name][0][n]}" for name, n in keys]
        omission = ablate(lines, complete)
        if omission:
            omit, removed = omission
            full = "\n".join(lines)
            return item("fever", raw["id"], "shared_task_dev", raw["claim"], full, raw["label"],
                        full=full, omit=omit, original_gold=raw["label"], omit_gold=NEI, omit_gold_origin="constructed",
                        rationale_groups=complete, evidence_sentence_refs=keys, removed_sentence_indices=removed,
                        corpus_members=sorted({pages[name][1] for name, _ in keys}))
    return None


def main():
    excluded = old_claims()
    for name in ("D2_NEW_DEVELOPMENT", "D2_NEW_ITEMS", "D3_SCIFACT_ITEMS"):
        excluded.update(claim_key(row["claim"]) for row in jsonl(STAGE / f"{name}.jsonl"))
    pool = sorted((row for row in jsonl(SOURCES / "fever_dev.jsonl")
                   if row["label"] in LABELS[:2] and claim_key(row["claim"]) not in excluded), key=lambda row: rank(str(row["id"])))
    wanted = {page_id(name) for row in pool for group in row["evidence"] for _, _, name, _ in group if name}
    found, trace = {}, []
    members = names_and_offsets()
    with ThreadPoolExecutor(max_workers=10) as workers:
        for offset in range(0, len(members), 10):
            for pages, info in workers.map(lambda entry: read_pages(entry, wanted), members[offset:offset+10]):
                found.update(pages)
                trace.append(info)
            counts, selection, seen = Counter(), [], set(excluded)
            for row in pool:
                key = claim_key(row["claim"])
                if key in seen or counts[row["label"]] >= 150:
                    continue
                if sample := material(row, found):
                    seen.add(key)
                    selection.append(sample)
                    counts[row["label"]] += 1
            print(f"FEVER archive members {len(trace)} · matched pages {len(found)} · candidates {dict(counts)}", flush=True)
            if len(selection) == 300:
                write_rows(STAGE / "D3_FEVER_ITEMS.jsonl", selection)
                write_once(STAGE / "D3_FEVER_SOURCE.json", (json.dumps({"url": ARCHIVE, "bytes": ARCHIVE_SIZE,
                    "archive_directory_sha256": sha256((SOURCES / "fever-zip-tail.bin").read_bytes()).hexdigest(),
                    "verified_scan_prefix": trace}, ensure_ascii=False, indent=2) + "\n").encode())
                return
    raise ValueError("Insufficient distinct FEVER groups after resolving the evidence archive")


if __name__ == "__main__":
    main()
