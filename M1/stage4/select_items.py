"""Construct the disjoint Stage 4 natural cohorts and SciFact ablations."""

from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import tarfile
import unicodedata

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parent
sys.path.insert(0, str(ROOT))

from m1_data import NEI, REFUTES, SUPPORTS, jsonl


SOURCES = STAGE / "sources"
LABELS = (REFUTES, SUPPORTS, NEI)
PREFIX = "M1-stage4-selection-v1:"


def claim_key(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def digest(data):
    return sha256(data).hexdigest()


def rank(text):
    return digest((PREFIX + text).encode())


def item(source, key, split, claim, evidence, label, **metadata):
    key = str(key)
    return {"dataset": source, "item_id": f"{source}:{key}", "source_record": key, "source_page": None,
            "source_split": split, "claim": claim, "evidence": evidence, "gold": label,
            "cluster_id": f"stage4:{rank(claim_key(claim))[:24]}", **metadata}


def old_claims():
    paths = list((ROOT / "data/raw/sufficient_facts").glob("*.jsonl"))
    paths += list((ROOT / "data/materials").glob("*.jsonl"))
    return {claim_key(row["claim"]) for path in paths for row in jsonl(path) if row.get("claim")}


def tar_rows(archive, suffix):
    entry = next(member for member in archive.getmembers() if member.isfile() and ("/" + member.name.lstrip("/")).endswith(suffix))
    with archive.extractfile(entry) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sci_fact():
    with tarfile.open(SOURCES / "scifact.checked.tar.gz") as archive:
        articles = {int(row["doc_id"]): row for row in tar_rows(archive, "/data/corpus.jsonl")}
        claims = {split: tar_rows(archive, f"/data/claims_{split}.jsonl") for split in ("train", "dev")}
    labels = {"SUPPORT": SUPPORTS, "CONTRADICT": REFUTES}
    for split, group in claims.items():
        for raw in group:
            docs = {int(doc): evidence for doc, evidence in raw["evidence"].items()}
            if len({r["label"] for evidence in docs.values() for r in evidence}) > 1:
                continue
            eligible = sorted(set(docs or raw["cited_doc_ids"]) & articles.keys())
            if not eligible:
                continue
            doc = eligible[0]
            article = articles[doc]
            sentences = article["abstract"]
            if not sentences or not all(isinstance(x, str) and x.strip() for x in sentences):
                continue
            sets = docs.get(doc, [])
            label = labels[sets[0]["label"]] if sets else NEI
            lines = [s.strip() for s in sentences]
            yield item("scifact", raw["id"], split, raw["claim"], "\n".join(lines), label,
                       evidence_document_id=doc, evidence_sentences=lines,
                       rationale_groups=[row["sentences"] for row in sets])


def healthver():
    labels = {"Supports": SUPPORTS, "Refutes": REFUTES, "Neutral": NEI}
    for split in ("train", "dev", "test"):
        with (ROOT / f"data/raw/healthver/healthver_{split}.csv").open(encoding="utf-8-sig", newline="") as source:
            for raw in csv.DictReader(source):
                if raw["claim"].strip() and raw["evidence"].strip():
                    yield item("healthver", f"{split}:{raw['id']}", split, raw["claim"].strip(),
                               raw["evidence"].strip(), labels[raw["label"]])


def check_covid():
    labels = {"SUPPORT": SUPPORTS, "REFUTE": REFUTES, "NOTENOUGHINFO": NEI}
    with tarfile.open(SOURCES / "check-covid.tgz") as archive:
        corpus = {row["cord_id"]: row for row in tar_rows(archive, "/Check-COVID/corpus.json")}
        files = {"train": ("composed+extracted",), "dev": ("composed+extracted",), "test": ("composed", "extracted")}
        for split, subsets in files.items():
            for subset in subsets:
                for raw in tar_rows(archive, f"/Check-COVID/{split}/covidCheck_{split}_{subset}.json"):
                    article = corpus.get(raw["cord_id"])
                    if article and article["abstract"] and raw["evidence_set"]:
                        evidence = "\n".join(s.strip() for s in article["abstract"] if s.strip())
                        if evidence:
                            group = re.sub(r"_\d+$", "", raw["id"])
                            yield item("check_covid", raw["id"], split, raw["claim"], evidence, labels[raw["label"]],
                                       group=group, evidence_document_id=raw["cord_id"], evidence_indices=raw["evidence_set"])


def select(rows, targets, claims, families, *, dev=False, fill=False):
    selected = []
    order = sorted(rows, key=lambda row: (row["source_split"] != "train" if dev else row["source_split"] == "train",
                                          rank(row["item_id"])))
    def eligible(row):
        return (claim_key(row["claim"]) not in claims and row.get("group", row["item_id"]) not in families
                and (not dev or row["source_split"] == "train"))

    def take(row):
        claims.add(claim_key(row["claim"]))
        families.add(row.get("group", row["item_id"]))
        selected.append(row)

    for label, target in zip(LABELS, targets, strict=True):
        available = [row for row in order if row["gold"] == label and eligible(row)]
        target_end = len(selected) + target
        for row in available:
            if len(selected) == target_end:
                break
            if eligible(row):
                take(row)
    if fill:
        for row in order:
            if len(selected) == sum(targets):
                break
            if eligible(row) and row["gold"] != NEI:
                take(row)
    if len(selected) != sum(targets):
        raise ValueError(f"Only {len(selected)} of {sum(targets)} eligible items for {rows[0]['dataset']}")
    return sorted(selected, key=lambda row: rank(row["item_id"]))


def ablate(lines, groups):
    remaining = [set(group) for group in groups]
    if not remaining or any(not group or min(group) < 0 or max(group) >= len(lines) for group in remaining):
        return None
    removed = set()
    while remaining:
        hits = Counter(index for group in remaining for index in group)
        index = min(hits, key=lambda key: (-hits[key], key))
        removed.add(index)
        remaining = [group for group in remaining if index not in group]
    kept = "\n".join(line for n, line in enumerate(lines) if n not in removed)
    return (kept, sorted(removed)) if kept.strip() else None


def scifact_ablation(pool, claims):
    available = []
    for row in pool:
        omission = ablate(row["evidence_sentences"], row["rationale_groups"])
        if omission:
            omit, indices = omission
            available.append({**row, "full": row["evidence"], "omit": omit, "removed_sentence_indices": indices,
                              "original_gold": row["gold"], "omit_gold": NEI, "omit_gold_origin": "constructed"})
    return select(available, (150, 150, 0), claims, set(), fill=True)


def write_once(path, payload):
    if path.is_file():
        if path.read_bytes() != payload:
            raise ValueError(f"Data freeze differs from existing artifact {path.name}")
        return
    with path.open("xb") as output:
        output.write(payload)


def write_rows(path, rows):
    write_once(path, b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode() for row in rows))


def main():
    claims = old_claims()
    development, formal, pools = [], [], [list(loader()) for loader in (sci_fact, healthver, check_covid)]
    for rows in pools:
        families = set()
        dev = select(rows, (7, 7, 6), claims, families, dev=True)
        confirm = select(rows, (100, 100, 100), claims, families)
        development.extend(dev)
        formal.extend(confirm)
        print(rows[0]["dataset"], len(dev), dict(Counter(row["gold"] for row in confirm)))
    write_rows(STAGE / "D2_NEW_DEVELOPMENT.jsonl", development)
    write_rows(STAGE / "D2_NEW_ITEMS.jsonl", formal)
    write_rows(STAGE / "D3_SCIFACT_ITEMS.jsonl", scifact_ablation(pools[0], claims))


if __name__ == "__main__":
    main()
