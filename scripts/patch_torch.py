"""Apply a version-checked diagnostic patch to a dedicated PyTorch checkout."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def patch(source):
    tag = subprocess.check_output(["git", "describe", "--tags", "--exact-match", "HEAD"], cwd=source, text=True).strip()
    if tag != "v2.13.0":
        raise SystemExit(f"Expected v2.13.0, got {tag}")
    header = source / "aten/src/ATen/core/dispatch/Dispatcher.h"
    cpp = source / "aten/src/ATen/core/dispatch/Dispatcher.cpp"
    h = header.read_text()
    c = cpp.read_text()
    if "AtlasTraceGuard" in h:
        raise SystemExit("Already patched; reuse this build or use a clean checkout.")
    declaration = (ROOT / "trace/atlas_trace.h.inc").read_text()
    implementation = (ROOT / "trace/atlas_trace.cpp.inc").read_text()
    h = h.replace("namespace c10 {", "namespace c10 {\n" + declaration, 1)
    for kind, keys in [("call", "dispatchKeySet"), ("redispatch", "currentDispatchKeySet"),
                       ("callBoxed", "dispatchKeySet"), ("redispatchBoxed", "dispatchKeySet")]:
        # Match starts at the nearest preprocessor condition, not a previous function.
        pos = h.index(f'"[{kind}]"')
        start = h.rfind("#if defined(HAS_TORCH_SHOW_DISPATCH_TRACE)", 0, pos)
        end = h.index("#endif", pos) + len("#endif")
        h = h[:start] + f'  AtlasTraceGuard atlas_trace("{kind}", op, {keys});\n' + h[start:end] + h[end:]
    # Also trace the explicit direct-key entry which upstream text tracing omits.
    pos = h.index("inline void Dispatcher::callBoxedForDispatchKey(")
    insertion = h.index("  const auto& kernel =", pos)
    h = h[:insertion] + '  AtlasTraceGuard atlas_trace("callBoxedForDispatchKey", op, dispatchKeySet, dk, true);\n' + h[insertion:]
    # Emit selection only after lookup succeeds, before RecordFunction/kernel execution.
    for signature in ["Return Dispatcher::call(", "Return Dispatcher::redispatch(",
                      "void Dispatcher::callBoxed(", "void Dispatcher::callBoxedForDispatchKey(",
                      "void Dispatcher::redispatchBoxed("]:
        pos = h.index(signature)
        lookup = h.index("const ", h.index("AtlasTraceGuard atlas_trace", pos))
        if "ForDispatchKey" in signature:
            end = h.index("  })();", lookup) + len("  })();")
        else:
            end = h.index(";", lookup) + 1
        h = h[:end] + "\n  atlas_trace.selected();" + h[end:]
    includes = "\n#include <atomic>\n#include <cstdlib>\n#include <exception>\n#include <fstream>\n#include <sstream>\n#include <thread>\n#include <unistd.h>\n#include <c10/core/impl/LocalDispatchKeySet.h>\n"
    c = includes + c
    c = c.replace("namespace c10 {", "namespace c10 {\n" + implementation, 1)
    header.write_text(h)
    cpp.write_text(c)
    fingerprint = hashlib.sha256((declaration + implementation).encode()).hexdigest()
    (source / "atlas-build.json").write_text(json.dumps({"torch_version": "2.13.0", "trace_format": 2,
        "patch_sha256": fingerprint, "upstream_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()}))
    print("Patched five dispatcher boundaries:", fingerprint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    patch(parser.parse_args().source.resolve())
