#!/usr/bin/env python3
"""Export a real, pinned CPU PyTorch registry without importing backend extensions."""
import argparse
import gzip
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from snapshot_model import FORMAT_VERSION, VERSION, entry_kind, parse_registrations, parse_table, read_native_metadata
from trace_privacy import scrub


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scrub(value), ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


def collect_scenarios(torch):
    """Profiler operator events, NOT dispatch-key traces; no overload inference."""
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    y = torch.ones_like(x)
    cases = [
        ("add", "aten::add.Tensor", "连续 CPU float32 相加", "torch.add(x, y)", lambda: torch.add(x, y)),
        ("repeat", "aten::repeat", "重复张量", "x.repeat(2, 1)", lambda: x.repeat(2, 1)),
        ("reshape-contiguous", "aten::reshape", "连续输入 reshape", "x.reshape(2, 6)", lambda: x.reshape(2, 6)),
        ("reshape-transposed", "aten::reshape", "转置输入 reshape", "x.t().reshape(2, 6)", lambda: x.t().reshape(2, 6)),
        ("stack", "aten::stack", "两个张量 stack", "torch.stack([x, y])", lambda: torch.stack([x, y])),
        ("flatten", "aten::flatten.using_ints", "展平连续张量", "x.flatten()", lambda: x.flatten()),
        ("linear", "aten::linear", "无 bias 的线性变换", "torch.nn.functional.linear(x, y)", lambda: torch.nn.functional.linear(x, y)),
        ("mm", "aten::mm", "矩阵乘法", "torch.mm(x, y.t())", lambda: torch.mm(x, y.t())),
    ]
    scenarios = []
    for case_id, operator, title, expression, call in cases:
        with torch.no_grad():
            call()  # Warm up before observation; no tensor printing inside capture.
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as prof:
                call()
        events = [event for event in prof.events() if event.name.startswith("aten::")]
        ids = {id(event): i for i, event in enumerate(events)}
        rows = []
        for i, event in enumerate(events):
            parent = event.cpu_parent
            while parent is not None and id(parent) not in ids:
                parent = parent.cpu_parent
            rows.append({"id": i, "name": event.name, "parent": ids.get(id(parent)),
                         "shapes": event.input_shapes})
        scenarios.append({"id": case_id, "operator": operator, "title": title, "expression": expression,
                          "context": "eager · CPU · float32 · torch.no_grad() · requires_grad=False",
                          "inputs": "x = arange(12, dtype=float32).reshape(3,4); y = ones_like(x)",
                          "events": rows, "evidence": "torch.profiler CPU events",
                          "limitations": "事件名称通常不含重载；父子关系是本场景的算子事件嵌套，不是 dispatch key 轨迹，也不覆盖其他输入分支。"})
    return scenarios


def export(output, with_traces):
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    import torch
    import torchgen

    if str(torch.__version__).split("+", 1)[0] != VERSION:
        raise SystemExit(f"Expected PyTorch {VERSION}, got {torch.__version__}; refusing to mislabel data.")
    if torch.version.cuda is not None or getattr(torch.version, "hip", None) is not None:
        raise SystemExit("Use the CPU-only PyTorch build for this baseline snapshot.")
    if "torch_dfu" in sys.modules or torch._C._get_privateuse1_backend_name() != "privateuseone":
        raise SystemExit("Run in a clean process without a PrivateUse1 backend extension.")
    native_path = Path(torchgen.__file__).parent / "packaged/ATen/native/native_functions.yaml"
    native = read_native_metadata(native_path)
    distribution = importlib.metadata.distribution("torch")
    license_files = [file for file in distribution.files or [] if str(file).endswith(".dist-info/licenses/LICENSE")]
    if len(license_files) != 1:
        raise SystemExit("Could not locate the PyTorch wheel license; keep license attribution with exported YAML.")
    output.mkdir(parents=True, exist_ok=True)
    (output / "PYTORCH_LICENSE.txt").write_bytes(Path(distribution.locate_file(license_files[0])).read_bytes())
    names = sorted(name for name in torch._C._dispatch_get_all_op_names() if name.startswith("aten::"))
    shards = {f"{i:02x}": {} for i in range(32)}
    summaries = []
    statuses = Counter()
    all_keys = set()
    for name in names:
        raw_dump = torch._C._dispatch_dump(name)
        raw_table = torch._C._dispatch_dump_table(name)
        registrations = parse_registrations(raw_dump)
        computed = parse_table(raw_table)
        base, _, overload = name.partition(".")
        schema = str(torch._C._dispatch_find_schema_or_throw(base, overload).schema())
        shard = f"{hashlib.sha256(name.encode()).digest()[0] % 32:02x}"
        direct = [row["key"] for row in registrations if not row["inactive"]]
        private = next((row for row in computed if row["key"] == "PrivateUse1"), None)
        cpu = next((row for row in computed if row["key"] == "CPU"), None)
        status = entry_kind(private)
        statuses[status] += 1
        all_keys.update(row["key"] for row in computed)
        record = {"name": name, "schema": schema, "registrations": registrations,
                  "computed": computed, "raw_dump": raw_dump, "raw_table": raw_table,
                  "native": native.get(name), "execution_verified": False}
        shards[shard][name] = record
        summaries.append({"name": name, "schema": schema, "shard": shard, "status": status,
                          "cpu_status": entry_kind(cpu), "direct_keys": direct,
                          "composites": [key for key in direct if key.startswith("Composite")],
                          "delegate": native.get(name, {}).get("fields", {}).get("structured_delegate")})
    for shard, records in shards.items():
        path = output / "ops" / f"{shard}.json.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(scrub(records), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        path.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
        # Only remove the obsolete, exactly named generated shard from older exports.
        path.with_suffix("").unlink(missing_ok=True)
    scenarios = collect_scenarios(torch) if with_traces else []
    write_json(output / "scenarios.json", scenarios)
    metadata = {"format_version": FORMAT_VERSION, "torch_version": str(torch.__version__),
                "target_version": VERSION, "shard_encoding": "gzip", "git_version": torch.version.git_version,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "python_version": platform.python_version(), "platform": platform.platform(),
                "scope": "ATen operators registered after importing CPU-only torch; no third-party backend imported",
                "native_metadata": "torchgen/packaged/ATen/native/native_functions.yaml",
                "native_sha256": hashlib.sha256(native_path.read_bytes()).hexdigest(),
                "build_config": torch.__config__.show(), "operator_count": len(names),
                "status_counts": dict(statuses), "dispatch_keys": sorted(all_keys),
                "scenario_count": len(scenarios),
                "limitations": ["No actual PrivateUse1 execution was performed.",
                                "Computed table entries are not an execution sequence.",
                                "Composite dependencies are not inferred from registration alone."]}
    # Publish index last so it only advertises a completed export.
    write_json(output / "index.json", {"metadata": metadata, "operators": summaries})
    print(json.dumps({"output": str(output), "operators": len(names), "scenarios": len(scenarios), "status_counts": statuses}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "public/data")
    parser.add_argument("--with-traces", action="store_true", help="Capture eight real CPU examples")
    args = parser.parse_args()
    export(args.output, args.with_traces)
