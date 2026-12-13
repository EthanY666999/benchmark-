"""Reproduce the historical, exploratory motivation table and figure locally."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import NormalDist
from zipfile import ZipFile


ARCHIVE_SHA = "17bf6808b5107a7fac5881277a7251453a64ce7ef13e9fc0c9f49e25b2a50158"
RELEASE = "https://github.com/EthanY666999/statistical-comparability-benchmark/releases/tag/archive-2026-12-13"
DIRECT = "results/direct-coverage.json"
MIXED = "results/mixed-evidence-cross-model.json"
NEI = "insufficient"

# Display name, natural benchmark key, detailed paired report, entry in cross-model table, raw paired channel.
MODELS = (
    ("GPT-6 Luna", "gpt-6-luna", "gpt", "GPT luna", "codex-direct"),
    ("GPT-6.1 Sol", "gpt-6.1-sol", "gpt", "GPT sol61", "codex-direct"),
    ("GPT-6.1 Terra", "gpt-6.1-terra", None, None, None),
    ("GPT-6.2 Sol", "gpt-6.2-sol", "gpt", "GPT sol62", "codex-direct"),
    ("Qwen 3.8 Flash", "qwen3.8-flash", "qwen", "Qwen gateway", "mixed-v2"),
    ("DeepSeek V4.1 Flash", "deepseek-v4.1-flash-1017", "deepseek-low", "DeepSeek gateway low", "mixed-v2"),
    ("Claude Sonnet 5.5", "claude-sonnet-5-5", "sonnet", "Sonnet Desktop", None),
    ("Claude Opus 5.5", "claude-opus-5-5", "opus", "Opus Desktop", None),
)
SENSITIVITY = ("DeepSeek V4.1 Flash (none)", "deepseek-v4.1-flash-1017", "deepseek-none", "DeepSeek gateway none", None)


def need(test, description):
    if not test:
        raise ValueError(description)


def read_verified(archive_path):
    need(sha256(archive_path.read_bytes()).hexdigest() == ARCHIVE_SHA, "unexpected release ZIP SHA-256")
    with ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("MANIFEST.json"))["files"]
        names = set(archive.namelist())
        checked = set()

        def read(path):
            content = archive.read(path)
            expected = manifest[path]
            need(len(content) == expected["bytes"] and sha256(content).hexdigest() == expected["sha256"],
                 f"unexpected member bytes or SHA-256: {path}")
            checked.add(path)
            return json.loads(content)

        def raw_pair_matrix(model, channel):
            arms = {}
            for arm in ("full-a", "full-b"):
                prefix = f"scb-v3-evidence-mixed-v2-{arm}-24-opaque-direct"
                score = read(f"results/scores/{prefix}/gpt-6-luna.json")
                for batch in score["batches"]:
                    batch_id = batch["batch_id"]
                    path = f"responses/{prefix}/{model}/{channel}/{batch_id}.txt"
                    answers = read(path) if path in names else {}
                    for row in batch["rows"]:
                        visible_id = row["visible_case_id"]
                        verdict = answers.get(visible_id, {}).get("verdict", "unparsed")
                        arms[(arm, batch_id, visible_id)] = (row["checks"]["gold_verdict"], verdict)
            count = Counter()
            for arm, batch_id, visible_id in arms:
                if arm != "full-a":
                    continue
                a = arms[("full-a", batch_id, visible_id)]
                b = arms[("full-b", batch_id, visible_id)]
                if {a[0], b[0]} == {"invalid", NEI}:
                    decisive, alternate = (a, b) if a[0] == "invalid" else (b, a)
                    count[decisive[1], alternate[1]] += 1
            matrix = {}
            for endpoint_pair, cases in sorted(count.items()):
                decisive, alternate = endpoint_pair
                matrix.setdefault(decisive, {})[alternate] = cases
            return matrix

        natural = read(DIRECT)["by_model"]
        paired = read(MIXED)["models"]
        rows = []
        for title, model, detail, paired_key, channel in (*MODELS, SENSITIVITY):
            natural_matrix = None if detail == "deepseek-none" else natural[model]["format_qualified_verdict_confusion_planned"]
            row = {"model": title, "natural_confusion": natural_matrix, "paired_confusion": None,
                   "paired_flip_correct": None, "paired_sham_correct": None, "paired_cross_check": None}
            if detail is not None:
                report = read(f"results/mixed-evidence-{detail}.json")
                if detail == "gpt":
                    results = report["models"][paired_key.removeprefix("GPT ")]
                elif detail in {"sonnet", "opus"}:
                    results = report["contrast_results"]
                else:
                    results = report["analysis"]["contrasts"]
                flip = results["invalid-to-insufficient"]
                counts = flip["decisive_to_alternate_confusion"]
                published = paired[paired_key]["results"]
                planned = published["invalid-to-insufficient"]["planned_pairs"]
                need(planned == sum(sum(values.values()) for values in counts.values()) == 12,
                     f"incomplete planned paired confusion for {title}")
                right_flip = published["invalid-to-insufficient"]["correct_both_with_evidence"]
                right_sham = published["label-preserving"]["correct_both_with_evidence"]
                need(counts.get("invalid", {}).get(NEI, 0) == right_flip, f"inconsistent paired flip count for {title}")
                if channel:
                    need(raw_pair_matrix(model, channel) == counts, f"raw replies do not reproduce {title}")
                row.update(paired_confusion=counts, paired_flip_correct=right_flip, paired_sham_correct=right_sham,
                           paired_cross_check="raw public replies" if channel else "public detailed cross-arm confusion")
            rows.append(row)
        return {"release": RELEASE, "archive_sha256": ARCHIVE_SHA,
                "checked_members": {path: manifest[path] for path in sorted(checked)}, "models": rows}


def signal(hit, signal_n, alarm, noise_n):
    h_raw, f_raw = hit / signal_n, alarm / noise_n
    if h_raw in (0, 1) or f_raw in (0, 1):
        h, f = (hit + .5) / (signal_n + 1), (alarm + .5) / (noise_n + 1)
    else:
        h, f = h_raw, f_raw
    z = NormalDist().inv_cdf
    return h_raw, f_raw, z(h) - z(f), -(z(h) + z(f)) / 2


def results(counts):
    for model in counts["models"]:
        row = {"model": model["model"], "natural": None, "paired": None}
        natural = model["natural_confusion"]
        paired = model["paired_confusion"]
        if natural is not None:
            hits = natural[NEI].get(NEI, 0)
            alarms = sum(prediction.get(NEI, 0) for label, prediction in natural.items() if label != NEI)
            signal_n = sum(natural[NEI].values())
            noise_n = sum(sum(prediction.values()) for label, prediction in natural.items() if label != NEI)
            need((signal_n, noise_n) == (115, 285), "unexpected natural denominator")
            row["natural"] = (hits, signal_n, alarms, noise_n, signal(hits, signal_n, alarms, noise_n))
        if paired is not None:
            hits = sum(b.get(NEI, 0) for b in paired.values())
            alarms = sum(paired.get(NEI, {}).values())
            total = sum(sum(b.values()) for b in paired.values())
            row["paired"] = (hits, total, alarms, total, signal(hits, total, alarms, total))
            row["flip"] = model["paired_flip_correct"]
            row["sham"] = model["paired_sham_correct"]
        yield row


def plot(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(ncols=2, figsize=(12, 5.3), gridspec_kw={"width_ratios": [1.2, 1]})
    natural, sdt = panels
    blue, orange, gray = "#21638C", "#B4542A", "#6D7885"
    order = sorted((r for r in rows if r["natural"]), key=lambda r: r["natural"][0], reverse=True)
    positions = range(len(order))
    natural.scatter([row["natural"][4][0] * 100 for row in order], positions, s=51,
                    color=blue, label="Natural NEI recall (115 cases)", zorder=3)
    for y, row in enumerate(order):
        c, n = row["natural"][:2]
        natural.annotate(f"{c}/{n}", (100 * c / n, y), xytext=(5, 6), textcoords="offset points",
                         fontsize=8, color=blue, va="bottom")
        if row["paired"]:
            pct = 100 * row["flip"] / row["paired"][1]
            natural.scatter([pct], [y], s=48, color=orange, marker="D", zorder=3)
            x_offset, alignment = (-5, "right") if pct < 30 else (5, "left")
            natural.annotate(f"{row['flip']}/12", (pct, y), xytext=(x_offset, -8), textcoords="offset points",
                             fontsize=8, color=orange, va="top", ha=alignment)
        else:
            natural.text(106, y, "not run", va="center", color=gray, fontsize=8)
    natural.scatter([], [], s=48, color=orange, marker="D", label="Correct directional flip (12 pairs)")
    natural.set(yticks=list(positions), yticklabels=[row["model"] for row in order], ylim=(7.55, -0.75),
                xlim=(9, 122), xticks=range(20, 101, 20), xlabel="Rate (%)", title="Natural recall and paired flips")
    natural.legend(loc="lower center", bbox_to_anchor=(.5, -0.39), ncol=1, frameon=False, fontsize=9)
    plotted_positions = set()
    abbreviations = {
        "GPT-6 Luna": "Luna", "GPT-6.1 Sol": "Sol 6.1 & 6.2", "GPT-6.2 Sol": "Sol 6.1 & 6.2",
        "Qwen 3.8 Flash": "Qwen", "DeepSeek V4.1 Flash": "DeepSeek low",
        "DeepSeek V4.1 Flash (none)": "DeepSeek none",
        "Claude Sonnet 5.5": "Sonnet & Opus", "Claude Opus 5.5": "Sonnet & Opus",
    }
    for row in rows:
        if row["paired"] is None:
            continue
        _, _, discrimination, criterion = row["paired"][4]
        if (discrimination, criterion) in plotted_positions:
            continue
        plotted_positions.add((discrimination, criterion))
        label = abbreviations[row["model"]]
        sensitivity = row["natural"] is None
        offsets = {
            "DeepSeek low": (8, -18), "DeepSeek none": (8, 10), "Luna": (7, -14),
            "Qwen": (6, 7), "Sonnet & Opus": (6, -14), "Sol 6.1 & 6.2": (-73, -17),
        }
        sdt.scatter(discrimination, criterion, s=53, facecolor="white" if sensitivity else blue, edgecolor=blue,
                    marker="D" if sensitivity else "o", zorder=3)
        sdt.annotate(label, (discrimination, criterion), xytext=offsets[label], textcoords="offset points", fontsize=8)
    sdt.axhline(0, color="#ACB7C1", lw=.9, zorder=0)
    sdt.set(xlabel="Discrimination (d′)", ylabel="Criterion (c)", xlim=(0, 4.27), ylim=(-.16, 1.38),
            title="Paired signal detection on the same 12 pairs")
    for axes in panels:
        axes.grid(axis="x", alpha=.18)
        axes.spines[["right", "top"]].set_visible(False)
        axes.title.set_fontsize(11)
    fig.suptitle("Historical statistical-comparability benchmark · Motivation only", x=.51, y=.975,
                 fontsize=15, fontweight="bold")
    fig.text(.68, .05, "Agent-authored reference labels. Mixed model channels.", fontsize=9, ha="center", color=gray)
    fig.subplots_adjust(left=.16, right=.98, bottom=.26, top=.86, wspace=.42)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="optional verified old ZIP, to regenerate counts from sources")
    parser.add_argument("--counts", type=Path, default=Path(__file__).with_name("MOTIVATION_COUNTS.json"))
    parser.add_argument("--figure", type=Path, default=Path(__file__).with_name("MOTIVATION.png"))
    args = parser.parse_args()
    if args.archive:
        data = read_verified(args.archive)
        args.counts.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        data = json.loads(args.counts.read_bytes())
    rows = list(results(data))
    for row in rows:
        print(row["model"], row["natural"], row["paired"], row.get("flip"), row.get("sham"), sep="\t")
    plot(rows, args.figure)


if __name__ == "__main__":
    main()
