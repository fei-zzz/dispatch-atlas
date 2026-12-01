#!/usr/bin/env python3
"""Run isolated CPU / PrivateUse1 cases and export genuine Dispatcher traces."""
import argparse
import importlib
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor

from trace_model import parse_events, enrich, summarize
from trace_privacy import public_package
from trace_scenarios import CASE_NAMES, scenario as expanded_scenario
from trace_variants import VARIANTS

ROOT = Path(__file__).resolve().parents[1]
PROFILES = json.loads((ROOT / 'trace/profiles.json').read_text())


def setup_reference(torch):
    from torch.utils.cpp_extension import load
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("MAX_JOBS", "2")
    load(name="atlas_reference", sources=[str(ROOT / "trace/reference_backend.cpp")],
         extra_cflags=["-O0", "-g0"], is_python_module=False, verbose=False)
    torch.utils.rename_privateuse1_backend("atlas")
    torch._register_device_module("atlas", SimpleNamespace(
        is_available=lambda: True, device_count=lambda: 1, current_device=lambda: 0,
        _is_in_bad_fork=lambda: False, manual_seed_all=lambda seed: None))


def worker(args):
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    os.environ["ATLAS_REFERENCE_PROFILE"] = args.profile
    os.environ["ATLAS_REFERENCE_POLICY"] = args.policy
    import torch
    if str(torch.__version__).split("+", 1)[0] != "2.13.0": raise RuntimeError("PyTorch 2.13.0 required")
    if args.backend == "atlas-reference": setup_reference(torch)
    elif args.backend == "external": importlib.import_module(args.backend_module)
    device = "cpu" if args.backend == "cpu" else ("atlas:0" if args.backend == "atlas-reference" else args.device)
    destination = Path(args.worker)
    raw_path = destination / "events.jsonl"
    raw_path.write_text("")
    if args.script:
        import runpy
        call = lambda: runpy.run_path(args.script, run_name="__main__")
        expected = None
        context = {"expression": Path(args.script).name, "inputs": [], "setup": "User script; whole script captured. No automatic device conversion."}
    else:
        call, expected, context = expanded_scenario(torch, args.case, device)
    # Environment switch is read at each diagnostic boundary; setup and result
    # validation are intentionally outside the capture region.
    outcome, error, validation = "ok", None, "not-run"
    try:
        with torch.no_grad():
            os.environ["ATLAS_TRACE_FILE"] = str(raw_path)
            try: result = call()
            finally: os.environ.pop("ATLAS_TRACE_FILE", None)
            if expected:
                from torch.utils._pytree import tree_map
                torch.testing.assert_close(tree_map(lambda value: value.cpu() if isinstance(value, torch.Tensor) else value, result), expected())
                validation = "cpu-reference-passed"
    except Exception as exc:
        os.environ.pop("ATLAS_TRACE_FILE", None)
        outcome = "error"
        error = {"type": type(exc).__name__, "message": str(exc), "python_stack": traceback.format_exc()}
    events = parse_events(raw_path.read_text().splitlines())
    if not events: raise RuntimeError("No dispatcher events: use the patched trace build, not the stock wheel")
    names = sorted({row["op"] for row in events})
    registry = {name: {"raw_dump": torch._C._dispatch_dump(name), "raw_table": torch._C._dispatch_dump_table(name)} for name in names}
    enriched_registry, registry_id = enrich(events, registry, args.backend)
    if args.backend == 'atlas-reference':
        for op in PROFILES[args.profile]['ops']:
            if not torch._C._dispatch_has_kernel_for_dispatch_key(op, 'PrivateUse1'):
                raise RuntimeError(f'Profile registration missing: {op}')
    data = {"id": f"{args.backend}-{args.profile}-{args.policy}-{args.case}", "name": args.case,
        "implementation": PROFILES[args.profile],
        "backend": args.backend, "profile": args.profile, "policy": args.policy, "device": device,
        "context": {**context, "mode": "eager / no_grad / single-thread caller"},
        "outcome": outcome, "error": error, "validation": validation, "events": events,
        "registry_id": registry_id, "registry": enriched_registry,
        "torch_version": str(torch.__version__), "torch_git": torch.version.git_version,
        "torch_config": torch.__config__.show(),
        "backend_source_sha256": hashlib.sha256((ROOT / "trace/reference_backend.cpp").read_bytes()).hexdigest() if args.backend == "atlas-reference" else None}
    (destination / "case.json").write_text(json.dumps(data, ensure_ascii=False))


def suite_configs():
    configs = [("cpu", "foundation", "strict", name) for name in CASE_NAMES]
    configs += [("atlas-reference", "foundation", "strict", name) for name in CASE_NAMES]
    configs += [("atlas-reference", "add-out", "strict", "add"),
                ("atlas-reference", "foundation", "explore", "sin"),
                ("atlas-reference", "foundation", "explore", "linear")]
    configs += [("atlas-reference", "add-out", "strict", name) for name in ("add-scalar", "add-broadcast", "view-add-reshape")]
    extra = {'mm-out':['linear','matmul-matrix','linear-relu'],
             'mm-relu':['linear-relu'], 'mul-out':['mul','mul-scalar','outer','attention'],
             'cat-out':['cat','stack','hstack','vstack']}
    for name,(family,*_) in VARIANTS.items():
        if family=='add': extra.setdefault('add-out',[]).append(name)
        if family=='matmul-matrix': extra['mm-out'].append(name)
    configs += [('atlas-reference',profile,'strict',name) for profile,names in extra.items() for name in names]
    return configs


def collect(args):
    manifest = json.loads(args.build_manifest.read_text())
    if manifest.get("torch_version") != "2.13.0" or manifest.get("trace_format") != 2:
        raise SystemExit("Unsupported build manifest")
    if args.suite:
        configs = suite_configs()
    else:
        configs = [(args.backend, args.profile, args.policy, args.case)]
    def capture(config):
        backend, profile, policy, name = config
        with tempfile.TemporaryDirectory(prefix="atlas-case-") as directory:
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", directory,
                   "--backend", backend, "--profile", profile, "--policy", policy, "--case", name]
            if args.script: cmd += ["--script", str(args.script.resolve())]
            if args.backend_module: cmd += ["--backend-module", args.backend_module, "--device", args.device]
            completed = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if completed.returncode:
                raise RuntimeError(f"Capture failed for {name}:\n{completed.stderr[-12000:]}")
            case = json.loads((Path(directory) / "case.json").read_text())
            if case["torch_git"] != manifest["upstream_commit"]:
                raise RuntimeError("Trace runtime and build manifest commits differ")
            print(case["id"], case["outcome"], len(case["events"]), flush=True)
            return case
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        cases = list(pool.map(capture, configs))
    package = {"format": "dispatch-atlas-trace", "version": 2, "metadata": {
        "torch_version": "2.13.0", "build": manifest, "generated_at": datetime.now(timezone.utc).isoformat(),
        "coverage": "Five ATen Dispatcher entry points; direct C++ calls and device kernel internals are not traced",
        "limitations": ["Only observed input branches are covered", "No cross-thread causal parent inference",
                        "Reference backend uses host memory; it is not hardware support evidence",
                        "Unexecuted branches after an error remain unknown"]},
        "cases": cases, "demands": summarize(cases)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(public_package(package), ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print("Wrote", args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker")
    parser.add_argument("--build-manifest", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "public/data/traces.json")
    parser.add_argument("--suite", action="store_true")
    parser.add_argument("--jobs",type=int,choices=range(1,5),default=3,help="Isolated capture processes in parallel (1-4)")
    parser.add_argument("--case", choices=CASE_NAMES, default="add")
    parser.add_argument("--backend", choices=["cpu", "atlas-reference", "external"], default="atlas-reference")
    parser.add_argument("--profile", choices=list(PROFILES), default="foundation")
    parser.add_argument("--policy", choices=["strict", "explore"], default="strict")
    parser.add_argument("--script", type=Path, help="Trusted local Python script, executed only on your machine")
    parser.add_argument("--backend-module", help="External backend module to import in the isolated child process")
    parser.add_argument("--device", default="privateuseone:0")
    args = parser.parse_args()
    if args.worker: worker(args)
    else:
        if not args.build_manifest: parser.error("--build-manifest is required")
        if args.backend == "external" and not args.backend_module: parser.error("--backend-module is required for external capture")
        if args.suite and args.script: parser.error("--suite and --script cannot be combined")
        collect(args)
