"""Validate and enrich observed dispatcher events, never invent unexecuted edges."""
import hashlib
import json
from snapshot_model import parse_registrations, parse_table, entry_kind


def parse_events(lines):
    events = []
    by_id = {}
    stacks = {}
    for number, line in enumerate(lines, 1):
        row = json.loads(line)
        if row["event"] == "enter":
            identity = row["id"]
            if identity in by_id:
                raise ValueError(f"Duplicate event ID at line {number}")
            thread = (row["pid"], row["thread"])
            stack = stacks.setdefault(thread, [])
            parent = stack[-1] if stack else -1
            if row["parent"] != parent:
                raise ValueError(f"Invalid event nesting at line {number}")
            event = {**row, "parent": None if parent == -1 else parent,
                     "selected": False, "status": "incomplete"}
            del event["event"]
            events.append(event)
            by_id[identity] = event
            stack.append(identity)
        elif row["event"] in ("selected", "exit"):
            event = by_id.get(row["id"])
            if event is None:
                raise ValueError(f"Orphan {row['event']} at line {number}")
            stack = stacks[(event["pid"], event["thread"])]
            if not stack or stack[-1] != event["id"]:
                raise ValueError(f"Non-nested {row['event']} at line {number}")
            if row["event"] == "selected":
                if event["selected"]:
                    raise ValueError("Duplicate selection")
                event["selected"] = True
            else:
                if row["status"] not in ("ok", "error"):
                    raise ValueError("Invalid completion status")
                event["status"] = row["status"]
                stack.pop()
        else:
            raise ValueError(f"Unknown trace event at line {number}")
    # A process crash can leave a valid prefix; retain it as incomplete.
    return events


def enrich(events, raw_registry, backend):
    registry = {}
    for name, dumps in raw_registry.items():
        registry[name] = {**dumps, "registrations": parse_registrations(dumps["raw_dump"]),
                          "computed": parse_table(dumps["raw_table"])}
    by_id = {event["id"]: event for event in events}
    for event in events:
        op = registry.get(event["op"], {})
        row = next((item for item in op.get("computed", []) if item["key"] == event["key"]), None)
        if event["kind"] == "callBoxedForDispatchKey":
            # This API selects a direct registration or backend fallback, not
            # the ordinary computed entry. Do not infer Composite selection.
            direct = next((r for r in op.get("registrations", []) if r["key"] == event["key"] and not r["inactive"]), None)
            event["origin"] = direct["description"] if direct else "Explicit key: backend fallback (ordinary computed table does not prove its source)"
            event["origin_key"] = direct["key"] if direct else "backend fallback"
            event["boundary"] = "direct" if direct else "fallback"
        else:
            event["origin"] = row["description"] if row else "No computed table entry"
            event["boundary"] = entry_kind(row)
            event["origin_key"] = None
            if row:
                location = row["description"].split(" [", 1)[0]
                match = next((r for r in op.get("registrations", []) if not r["inactive"] and r["description"].split(" :: ", 1)[0] == location), None)
                event["origin_key"] = match["key"] if match else row["kind"]
        parent = by_id.get(event["parent"])
        fallback_ancestor = parent and (parent.get("inside_cpu_fallback") or
            (backend == "atlas-reference" and parent["key"] == "PrivateUse1" and parent["boundary"] == "fallback"))
        event["inside_cpu_fallback"] = bool(fallback_ancestor)
        host_bridge = parent and (parent.get("inside_reference_impl") or
            (parent["key"] == "PrivateUse1" and parent["boundary"] == "direct"))
        event["inside_reference_impl"] = bool(host_bridge and backend == "atlas-reference")
        event["inside_host_bridge"] = bool(host_bridge and backend == "atlas-reference" and event["key"] == "CPU")
        event["gap"] = event["status"] == "error" and not event["selected"]
        event["evidence"] = "dispatcher-runtime"
    digest = hashlib.sha256(json.dumps(raw_registry, sort_keys=True).encode()).hexdigest()
    return registry, digest


def summarize(cases):
    demands = {}
    for case in cases:
        for event in case["events"]:
            # Only actual backend-specific gaps; CPU work beyond fallback is not
            # a PrivateUse1 implementation requirement.
            if event["key"] != "PrivateUse1" or event["inside_cpu_fallback"]:
                continue
            if not (event["gap"] or event["boundary"] == "fallback"):
                continue
            record = demands.setdefault(event["op"], {"op": event["op"], "blocked_cases": [], "fallback_cases": []})
            field = "blocked_cases" if event["gap"] else "fallback_cases"
            if case["id"] not in record[field]: record[field].append(case["id"])
    return sorted(demands.values(), key=lambda row: (-len(row["blocked_cases"]), row["op"]))
