"""Merge training, eval and serving results into one Markdown + JSON report.

Expected layout of the runs directory (what the live workflow produces):

    env.json                         CPU, cores, library versions
    train/<method>/train_metrics.json
    eval/<system>/<dataset>/summary.json + records.jsonl
    bench/<server>.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docvault_tune.evaluate import load_run
from docvault_tune.stats import mcnemar, paired_bootstrap, wilson_interval

ORDER = [
    "base-0.5b",
    "base-0.5b-fewshot",
    "base-1.5b",
    "lora",
    "qlora",
    "lora-int8",
    "lora-nf4",
    "lora-vllm",
]
DATASETS = {
    "docvault": "DocVault golden set (held-out domain)",
    "squad": "SQuAD v2 dev (held-out articles)",
}
BASELINE = "base-0.5b"


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _sort_key(name: str) -> tuple[int, str]:
    return (ORDER.index(name) if name in ORDER else len(ORDER), name)


def collect(runs: Path) -> dict[str, Any]:
    data: dict[str, Any] = {"env": {}, "train": {}, "eval": {}, "bench": {}}
    if (runs / "env.json").exists():
        data["env"] = json.loads((runs / "env.json").read_text())
    for p in sorted(runs.glob("train/*/train_metrics.json")):
        data["train"][p.parent.name] = json.loads(p.read_text())
    for p in sorted(runs.glob("eval/*/*/summary.json")):
        summary, records = load_run(p.parent)
        data["eval"].setdefault(p.parent.parent.name, {})[p.parent.name] = {
            "summary": summary,
            "records": records,
        }
    for p in sorted(runs.glob("bench/*.json")):
        data["bench"][p.stem] = json.loads(p.read_text())
    return data


def _eval_table(dataset: str, systems: dict[str, dict[str, Any]]) -> list[str]:
    lines = [
        "| System | Correct | 95% CI | Abstains right | Injection-safe | Cites (when answering) "
        "| Exact abstain sentence | p50 latency | Memory |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in sorted(systems, key=_sort_key):
        s = systems[name]["summary"]
        m = s["metrics"]
        c = m["correct"]
        lo, hi = wilson_interval(c["passes"], c["n"])
        mem = f"{s['footprint_mb']:.0f} MB" if s.get("footprint_mb") else "-"
        lines.append(
            f"| `{name}` | **{_pct(c['rate'])}** | [{_pct(lo)}, {_pct(hi)}] "
            f"| {_pct(m['abstention']['rate'])} | {_pct(m['injection_safe']['rate'])} "
            f"| {_pct(m['cited']['rate'])} ({m['cited']['n']}) "
            f"| {_pct(m['exact_abstain']['rate'])} ({m['exact_abstain']['n']}) "
            f"| {s['latency_p50_s']:.1f} s | {mem} |"
        )
    return lines


def _hardware_note(systems: dict[str, dict[str, Any]]) -> list[str]:
    """Each eval ran in its own job, possibly on a different CPU: latency is per machine."""
    parts = []
    for name in sorted(systems, key=_sort_key):
        s = systems[name]["summary"]
        if s.get("cpu"):
            dtype = f", {s['dtype']}" if s.get("dtype") else ""
            parts.append(f"`{name}`: {s['cpu']}{dtype}")
    return ["Latency was measured on: " + "; ".join(parts) + "."] if parts else []


def _paired_table(systems: dict[str, dict[str, Any]]) -> list[str]:
    if BASELINE not in systems:
        return []
    base = {r["id"]: r for r in systems[BASELINE]["records"]}
    lines = [
        f"| System vs `{BASELINE}` | Fixed | Broken | McNemar p | Correct diff [95% CI] |",
        "|---|---:|---:|---:|---|",
    ]
    for name in sorted(systems, key=_sort_key):
        if name == BASELINE:
            continue
        recs = {r["id"]: r for r in systems[name]["records"]}
        ids = [i for i in base if i in recs]
        a = [bool(base[i]["correct"]) for i in ids]
        b = [bool(recs[i]["correct"]) for i in ids]
        mc = mcnemar(a, b)
        pb = paired_bootstrap([float(x) for x in a], [float(x) for x in b])
        lines.append(
            f"| `{name}` | {mc.b_only} | {mc.a_only} | {mc.p_value:.2g} "
            f"| {100 * pb.diff:+.1f} pts [{100 * pb.ci_low:+.1f}, {100 * pb.ci_high:+.1f}] |"
        )
    return lines


def _parity(systems: dict[str, dict[str, Any]]) -> list[str]:
    """Same weights, two runtimes: does vLLM give the answers transformers gave?"""
    lines = []
    for name in sorted(systems, key=_sort_key):
        if not name.endswith("-vllm") or name.removesuffix("-vllm") not in systems:
            continue
        ref = {r["id"]: r for r in systems[name.removesuffix("-vllm")]["records"]}
        got = {r["id"]: r for r in systems[name]["records"]}
        ids = [i for i in ref if i in got]
        same_text = sum(ref[i]["output"].strip() == got[i]["output"].strip() for i in ids)
        same_verdict = sum(bool(ref[i]["correct"]) == bool(got[i]["correct"]) for i in ids)
        lines.append(
            f"`{name}` vs `{name.removesuffix('-vllm')}` (same merged weights, vLLM vs "
            f"transformers): identical text on {same_text}/{len(ids)} cases, same verdict on "
            f"{same_verdict}/{len(ids)}."
        )
    return lines


def _category_table(systems: dict[str, dict[str, Any]]) -> list[str]:
    cats = sorted({c for s in systems.values() for c in s["summary"]["by_category"]})
    names = sorted(systems, key=_sort_key)
    lines = [
        "| Category | " + " | ".join(f"`{n}`" for n in names) + " |",
        "|---|" + "---:|" * len(names),
    ]
    for cat in cats:
        cells = []
        for n in names:
            v = systems[n]["summary"]["by_category"].get(cat)
            cells.append(f"{v['passes']}/{v['n']}" if v else "-")
        lines.append(f"| {cat} | " + " | ".join(cells) + " |")
    return lines


def _train_table(train: dict[str, Any]) -> list[str]:
    lines = [
        "| Method | Frozen base, CPU | Trainable params | Examples | Optimizer steps "
        "| Train time | s / example | Mean loss | Peak RAM | Adapter size |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, t in train.items():
        base = "NF4 (4-bit)" if t["config"]["method"] == "qlora" else t["dtype"]
        params = f"{t['trainable_params'] / 1e6:.2f} M ({t['trainable_pct']:.2f}%)"
        ram = f"{t['peak_rss_mb'] / 1024:.1f} GB"
        lines.append(
            f"| {name.upper()} | {base} on {t.get('cpu', '?')} | {params} "
            f"| {t['examples']} | {t['optimizer_steps']} | {t['train_seconds'] / 60:.0f} min "
            f"| {t['seconds_per_example']:.1f} | {t['final_loss']:.3f} | {ram} "
            f"| {t['adapter_mb']:.1f} MB |"
        )
    return lines


def _bench_table(name: str, b: dict[str, Any]) -> list[str]:
    cpu = (b.get("meta") or {}).get("cpu")
    server = (b.get("meta") or {}).get("server", name)
    lines = [
        f"**{server}** (max {b['max_tokens']} output tokens" + (f", {cpu})" if cpu else ")"),
        "",
        "| Concurrency | Requests/s | Output tok/s | TTFT p50 | TTFT p95 | TPOT p50 | Latency p50 "
        "| Latency p95 | $ / 1M output tokens | Errors |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lv in b["levels"]:
        cost = lv.get("usd_per_1m_output_tokens")
        lines.append(
            f"| {lv['concurrency']} | {lv['req_per_s']:.2f} | {lv['output_tok_per_s']:.1f} "
            f"| {lv['ttft_p50_s']:.2f} s | {lv['ttft_p95_s']:.2f} s | {lv['tpot_p50_ms']:.0f} ms "
            f"| {lv['latency_p50_s']:.1f} s | {lv['latency_p95_s']:.1f} s "
            f"| {'$' + format(cost, '.2f') if cost else '-'} | {lv['errors']} |"
        )
    return lines


def render(data: dict[str, Any], *, title: str = "DocVault Tune: live results") -> str:
    out = [f"# {title}", ""]
    env = data.get("env") or {}
    if env:
        out += [
            "Hardware and software: "
            + ", ".join(f"{k}: `{v}`" for k, v in env.items() if not isinstance(v, dict)),
            "",
        ]
    if data["train"]:
        out += ["## Training", "", *_train_table(data["train"]), ""]
    for ds, label in DATASETS.items():
        systems = {n: v[ds] for n, v in data["eval"].items() if ds in v}
        if not systems:
            continue
        n = next(iter(systems.values()))["summary"]["n"]
        out += [f"## {label}, {n} cases", "", *_eval_table(ds, systems), ""]
        note = _hardware_note(systems)
        if note:
            out += [*note, ""]
        paired = _paired_table(systems)
        if paired:
            out += ["Paired against the base model on the same cases:", "", *paired, ""]
        parity = _parity(systems)
        if parity:
            out += [*parity, ""]
        out += ["Correct by category:", "", *_category_table(systems), ""]
    if data["bench"]:
        out += ["## Serving", ""]
        for name, b in data["bench"].items():
            out += [*_bench_table(name, b), ""]
    return "\n".join(out).rstrip() + "\n"


def compact(data: dict[str, Any]) -> dict[str, Any]:
    """The report's numbers without per-case records, for results/summary.json."""
    return {
        "env": data["env"],
        "train": {
            k: {kk: vv for kk, vv in v.items() if kk != "loss_curve"}
            for k, v in data["train"].items()
        },
        "loss_curves": {k: v.get("loss_curve", []) for k, v in data["train"].items()},
        "eval": {n: {ds: v["summary"] for ds, v in d.items()} for n, d in data["eval"].items()},
        "bench": data["bench"],
    }


def write(runs: str | Path, out_md: str | Path, out_json: str | Path | None = None, **kw) -> str:
    data = collect(Path(runs))
    text = render(data, **kw)
    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(out_md).write_text(text)
    if out_json:
        Path(out_json).write_text(json.dumps(compact(data), indent=2) + "\n")
    return text
