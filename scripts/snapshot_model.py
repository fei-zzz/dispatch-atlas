"""Lossless dump parsing. Unknown formats are retained, never guessed as support."""
import re

VERSION = "2.13.0"
FORMAT_VERSION = 1


def parse_registrations(raw):
    result = []
    for line in raw.splitlines():
        match = re.match(r"^([A-Za-z][A-Za-z0-9]*)(\[alias\])?( \(inactive\))?: (.*)$", line)
        if not match or "registered at " not in match[4]:
            continue
        if match[1] in ("name", "schema", "debug"):
            continue
        result.append({"key": match[1], "alias": bool(match[2]),
                       "inactive": bool(match[3]), "description": match[4]})
    return result


def parse_table(raw):
    result = []
    for line in raw.splitlines():
        match = re.match(r"^([A-Za-z][A-Za-z0-9]*): (.*)$", line)
        if not match:
            raise ValueError(f"Unrecognized dispatch table row: {line!r}")
        description = match[2]
        label = re.search(r"\[([^\]]+)\]$", description)
        result.append({"key": match[1], "description": description,
                       "kind": label[1] if label else "unknown",
                       "fallthrough": description.startswith("fallthrough ")})
    return result


def entry_kind(row):
    if row is None:
        return "missing"
    if row["fallthrough"]:
        return "fallthrough"
    if row["kind"] in ("math kernel", "default backend kernel"):
        return "composite"
    if row["kind"] == "backend fallback":
        return "fallback"
    if row["kind"] == "kernel":
        return "direct"
    return "other"


def read_native_metadata(path):
    """Extract only explicitly declared fields; retain entire YAML blocks as evidence.

    This intentionally isn't a YAML evaluator or torchgen reimplementation. Unknown
    fields and implicit codegen defaults are not interpreted.
    """
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("- func: ")]
    records = {}
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(lines)
        block = lines[start:end]
        schema = block[0][len("- func: "):].strip()
        name = "aten::" + schema.split("(", 1)[0]
        fields = {}
        for line in block[1:]:
            match = re.match(r"^  (structured_delegate|structured|variants|autogen|manual_kernel_registration): (.+)$", line)
            if match:
                fields[match[1]] = match[2].strip()
        dispatch = []
        in_dispatch = False
        for line in block[1:]:
            if line == "  dispatch:":
                in_dispatch = True
                continue
            if in_dispatch:
                if line.startswith("  ") and not line.startswith("    ") and line.strip() and not line.lstrip().startswith("#"):
                    in_dispatch = False
                match = re.match(r"^    ([A-Za-z0-9_, ]+): ([^#]+)", line)
                if match:
                    for key in match[1].split(","):
                        dispatch.append({"key": key.strip(), "implementation": match[2].strip()})
        records[name] = {"line": start + 1, "schema": schema, "fields": fields,
                         "dispatch": dispatch, "raw": "\n".join(block).rstrip()}
    return records
