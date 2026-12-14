"""Load and validate the fixed M1 zROC panel without estimating any statistics."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from m1_data import LABELS, NEI, REFUTES, SUPPORTS, jsonl
from m1_reproduce import SHARDS, date, verify_inputs
from m1_score import META, output_verdict


PROMPTS = ("base", "strict", "loose", "paraphrase_a", "paraphrase_b")
STATES = ("FULL", "OMIT-NEI")
ITEM_FIELDS = ("cluster_id", "dataset", "source_record", "source_page", "original_gold")


def _read_expected_panel(root, models):
    """Index the frozen H3 workload and only its matches from the main plan."""
    items = {}
    expected = {}
    cells = set()
    for block in ("h3", "main"):
        for shard in SHARDS[block]:
            shard_expected = expected[shard] = {}
            for row in jsonl(root / f"plans/{shard}.jsonl"):
                item = row["item_id"]
                state, prompt, model = row["condition"], row["prompt_variant"], row["model"]
                if block == "main" and (item not in items or state not in STATES):
                    continue
                identity = tuple(row[key] for key in ITEM_FIELDS)
                cell = item, model, prompt, state
                request_id = row["request_id"]
                permitted = ("base",) if block == "main" else PROMPTS[1:]
                if (
                    row["block"] != block or row["repeat"] != 0 or model not in models
                    or prompt not in permitted or state not in STATES
                    or not isinstance(item, str) or not item or not isinstance(identity[0], str) or not identity[0]
                    or identity[-1] not in (SUPPORTS, REFUTES)
                    or row["gold"] != (NEI if state == "OMIT-NEI" else identity[-1])
                    or request_id in shard_expected or cell in cells
                ):
                    raise ValueError(f"Invalid or repeated frozen zROC cell in {shard}: {request_id}")
                if items.setdefault(item, identity) != identity:
                    raise ValueError(f"Inconsistent metadata for paired item {item}")
                shard_expected[request_id] = {key: row[key] for key in META}
                cells.add(cell)
    clusters = {record[0] for record in items.values()}
    if len(items) != 400 or len(clusters) != 400:
        raise ValueError("The frozen H3 panel must contain 400 items on 400 distinct claim clusters")
    expected_cells = {(item, model, prompt, state) for item in items for model in models
                      for prompt in PROMPTS for state in STATES}
    if cells != expected_cells:
        raise ValueError("The frozen plans do not cover the entire 400 × 8 × 5 × 2 zROC panel")
    return items, expected


def _read_scored_panel(root, expected):
    found = {}
    for block in ("h3", "main"):
        planned = {}
        for shard in SHARDS[block]:
            shard_expected = expected[shard]
            if planned.keys() & shard_expected.keys():
                raise ValueError(f"Repeated request ID across the frozen {block} shards")
            planned.update(shard_expected)
        for row in jsonl(root / f"reproduced/{block}.scored.jsonl"):
            request_id = row["request_id"]
            if request_id not in planned:
                continue
            if request_id in found or any(row.get(key) != value for key, value in planned[request_id].items()):
                raise ValueError(f"Scored record differs from its frozen request: {request_id}")
            if (
                "verdict" not in row or row["verdict"] not in (*LABELS, None)
                or "failure_reason" not in row or (row["failure_reason"] is None) != (row["verdict"] is not None)
            ):
                raise ValueError(f"Invalid verdict or parse status in scored record: {request_id}")
            found[request_id] = row["verdict"], row["failure_reason"]
        if not planned.keys() <= found.keys():
            raise ValueError(f"Missing {len(planned.keys() - found.keys())} frozen zROC scores in {block}")
    return found


def _verify_original_scores(root, manifest, freeze_hash, expected, scored):
    """Match selected output bits to the original terminal responses and verified replay."""
    status = json.loads((root / "reproduced/reproduction_status.json").read_bytes())
    if status.get("mode") != "confirmatory_replay" or status.get("freeze_sha256") != freeze_hash:
        raise ValueError("The scored files lack a completed replay of the original freeze")
    frozen_at = date(manifest["frozen_at_utc"])
    for shard, selected in expected.items():
        plan_name, journal_name = f"plans/{shard}.jsonl", f"runs/{shard}.journal.jsonl"
        block = status["blocks"][shard]
        if (
            block.get("plan") != plan_name or block.get("journal") != journal_name
            or block.get("status") != "complete" or block.get("scheduled") != block.get("terminal")
        ):
            raise ValueError(f"The original {shard} replay is incomplete")
        digest = sha256()
        found = set()
        with (root / journal_name).open("rb") as journal:
            header_line = journal.readline()
            digest.update(header_line)
            header = json.loads(header_line)
            if (
                header.get("event") != "run_header" or header.get("phase") != "confirm"
                or header.get("freeze_sha256") != freeze_hash
                or header.get("input_sha256") != manifest["files"][plan_name]
                or date(header["created_at"]) < frozen_at
            ):
                raise ValueError(f"Header does not match the frozen plan: {journal_name}")
            for line in journal:
                if not line.endswith(b"\n"):
                    raise ValueError(f"Incomplete journal tail: {journal_name}")
                digest.update(line)
                event = json.loads(line)
                request_id = event.get("request_id")
                if event.get("event") != "attempt_finished" or not event.get("terminal") or request_id not in selected:
                    continue
                if (
                    request_id in found or event.get("phase") != "confirm"
                    or event.get("requested_model") != selected[request_id]["model"]
                    or output_verdict(event) != scored[request_id]
                ):
                    raise ValueError(f"Scored verdict differs from the original terminal reply: {request_id}")
                found.add(request_id)
            if digest.hexdigest() != block.get("journal_sha256") or journal.tell() != block.get("snapshot_bytes"):
                raise ValueError(f"Original journal differs from its completed replay snapshot: {journal_name}")
        if found != selected.keys():
            raise ValueError(f"Missing original terminal replies for {len(selected.keys() - found)} panel cells in {shard}")


def load_counts_panel(root):
    """Return the exact 400 × 8 × 5 × 2 panel, with axes ordered claim/model/prompt/state.

    Both arrays use uint8. Invalid replies have hit=0, valid=0, so the model
    can keep them in primary denominators or exclude them in its sensitivity.
    """
    root = Path(root).resolve()
    freeze_hash, manifest = verify_inputs(root)
    models = tuple(json.loads((root / "plans/models.json").read_bytes()))
    if len(models) != 8 or len(set(models)) != 8:
        raise ValueError("The original freeze must specify eight model configurations")
    item_info, expected = _read_expected_panel(root, models)
    scored = _read_scored_panel(root, expected)
    _verify_original_scores(root, manifest, freeze_hash, expected, scored)

    items = tuple(sorted(item_info))
    clusters = tuple(item_info[item][0] for item in items)
    dimensions = items, models, PROMPTS, STATES
    item_axis, model_axis, prompt_axis, state_axis = (
        {value: index for index, value in enumerate(levels)} for levels in dimensions
    )
    hit = np.zeros(tuple(map(len, dimensions)), dtype=np.uint8)
    valid = np.zeros_like(hit)
    for selected in expected.values():
        for request_id, row in selected.items():
            index = (item_axis[row["item_id"]], model_axis[row["model"]],
                     prompt_axis[row["prompt_variant"]], state_axis[row["condition"]])
            verdict, _ = scored[request_id]
            hit[index] = verdict == NEI
            valid[index] = verdict is not None
    return {"models": models, "prompts": PROMPTS, "states": STATES, "items": items,
            "clusters": clusters, "hit": hit, "valid": valid}
