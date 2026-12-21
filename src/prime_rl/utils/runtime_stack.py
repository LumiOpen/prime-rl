"""Read-only, private runtime facts; no GPU initialization or qualification claims."""

import argparse
import hashlib
import json
import os
import platform
import re
import shlex
import stat
import sys
from pathlib import Path

OS_FIELDS = {"ID", "VERSION_ID", "BUILD_ID", "VARIANT_ID"}
MAP_HEADER = re.compile(r"([0-9a-f]+)-([0-9a-f]+) ([r-][w-][x-][ps]) ([0-9a-f]+) ([0-9a-f]+):([0-9a-f]+) ([0-9]+)")


def unknown(reason, error=None):
    value = {"status": "unknown", "reason": reason}
    if error is not None:
        value["error_type"] = type(error).__name__
    return value


def read_field(path, *, binary=False):
    try:
        value = path.read_bytes().hex() if binary else path.read_text().strip()
    except (OSError, UnicodeError) as error:
        return unknown("unreadable", error)
    return {"status": "observed", "value": value} if value else unknown("empty")


def parse_os_release(text):
    """Select OS identity fields without evaluating shell syntax or retaining URLs."""
    result = {}
    for line in text.splitlines():
        key, separator, value = line.partition("=")
        if not separator or key not in OS_FIELDS:
            continue
        words = shlex.split(value)
        if len(words) != 1 or not words[0].strip() or key in result:
            raise ValueError("Invalid or duplicate OS identity field")
        result[key] = words[0]
    return result


def parse_maps(text):
    """Parse Linux maps, preserving names and making malformed rows explicit."""
    mappings, malformed = [], []
    for number, line in enumerate(text.splitlines(), 1):
        fields = line.split(maxsplit=5)
        match = MAP_HEADER.fullmatch(" ".join(fields[:5]))
        if match is None or int(match[1], 16) >= int(match[2], 16):
            malformed.append(number)
            continue
        name = fields[5] if len(fields) == 6 else None
        deleted = name is not None and name.endswith(" (deleted)")
        mappings.append({
            "start": int(match[1], 16), "end": int(match[2], 16), "permissions": match[3],
            "offset": int(match[4], 16), "device_major": int(match[5], 16),
            "device_minor": int(match[6], 16), "inode": int(match[7]),
            "path": name.removesuffix(" (deleted)") if deleted else name, "deleted": deleted,
        })
    return {"status": "observed" if mappings and not malformed else "unknown", "mappings": mappings,
            "malformed_lines": malformed}


def _stat_identity(value):
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def _mapped_identity(value):
    return value["device_major"], value["device_minor"], value["inode"]


def _hash_descriptor(descriptor, mapping):
    before = os.fstat(descriptor)
    if (os.major(before.st_dev), os.minor(before.st_dev), before.st_ino) != _mapped_identity(mapping):
        return unknown("mapped_inode_mismatch")
    if not stat.S_ISREG(before.st_mode):
        return unknown("not_regular_file")
    if os.read(descriptor, 4) != b"\x7fELF":
        return {"status": "not_elf", "content_sha256": None}
    os.lseek(descriptor, 0, os.SEEK_SET)
    digest = hashlib.sha256()
    remaining = before.st_size
    while remaining:
        block = os.read(descriptor, min(remaining, 1024 * 1024))
        if not block:
            return unknown("backing_file_truncated_during_hash")
        digest.update(block)
        remaining -= len(block)
    if _stat_identity(before) != _stat_identity(os.fstat(descriptor)):
        return unknown("backing_file_changed_during_hash")
    return {"status": "observed", "content_sha256": digest.hexdigest(), "size_bytes": before.st_size,
            "stat_device": before.st_dev, "stat_inode": before.st_ino,
            "mtime_ns": before.st_mtime_ns, "ctime_ns": before.st_ctime_ns,
            "scope": "mapped_backing_file_bytes_not_resident_or_executed_code"}


def mapped_file_identity(mapping, *, map_files):
    """Open the mapped object first; a pathname fallback must match its dev/inode."""
    reference = map_files / f"{mapping['start']:x}-{mapping['end']:x}"
    candidates = [("map_files", reference)]
    path = mapping["path"]
    if path is not None and path.startswith("/") and not mapping["deleted"] and "\\012" not in path:
        candidates.append(("pathname", Path(path)))
    failures = []
    for source, candidate in candidates:
        try:
            descriptor = os.open(candidate, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
            try:
                result = _hash_descriptor(descriptor, mapping)
            finally:
                os.close(descriptor)
        except OSError as error:
            failures.append({"source": source, "error_type": type(error).__name__})
            continue
        return {**result, "opened_via": source}
    return {**unknown("deleted_mapping_unresolved" if mapping["deleted"] else "backing_file_unreadable"),
            "attempts": failures}


def observe_libraries(*, proc_root=Path("/proc")):
    """Hash mapped ELF backing objects and check their mapping ranges again."""
    path = proc_root / "self/maps"
    try:
        before = parse_maps(path.read_text())
    except (OSError, UnicodeError) as error:
        return unknown("maps_unreadable", error)
    groups = {}
    for mapping in before["mappings"]:
        if mapping["inode"] and mapping["path"] is not None:
            key = (*_mapped_identity(mapping), mapping["path"], mapping["deleted"])
            groups.setdefault(key, []).append(mapping)
    files = [{"mappings": rows, "identity": mapped_file_identity(rows[0], map_files=proc_root / "self/map_files")}
             for rows in groups.values()]
    try:
        after = parse_maps(path.read_text())
    except (OSError, UnicodeError) as error:
        after = {**unknown("maps_recheck_unreadable", error), "mappings": []}
    for item in files:
        if any(row not in after["mappings"] for row in item["mappings"]):
            item["identity"] = unknown("mapping_changed_or_recheck_unavailable")
    before_files = [row for row in before["mappings"] if row["inode"] and row["path"] is not None]
    after_files = [row for row in after["mappings"] if row["inode"] and row["path"] is not None]
    complete = before["status"] == after["status"] == "observed" and before_files == after_files
    identities_known = all(item["identity"]["status"] != "unknown" for item in files)
    has_observed_elf = any(item["identity"]["status"] == "observed" for item in files)
    return {"status": "observed" if complete and identities_known and has_observed_elf else "unknown", "files": files,
            "malformed_lines": before["malformed_lines"], "mapping_population_stable": complete,
            "recheck": {key: value for key, value in after.items() if key != "mappings"},
            "executed_kernels": "not_observed"}


def pci_kind(class_id):
    """Classify inventory, without claiming allocation or use by this process."""
    value = int(class_id, 16)
    if not 0 <= value <= 0xFFFFFF:
        raise ValueError("PCI class must be a 24-bit value")
    base = value >> 16
    return "network" if base == 2 else "display_or_accelerator" if base in {3, 18} else None


def _link_name(path):
    try:
        return {"status": "observed", "value": path.resolve(strict=True).name}
    except (OSError, RuntimeError) as error:
        return unknown("unreadable", error)


def _module(path):
    return {"name": path.name, "fields": {
        name: read_field(path / name) for name in ("version", "srcversion", "taint", "initstate")},
        "loaded_build_id_note": read_field(path / "notes/.note.gnu.build-id", binary=True)}


def _pci_inventory(sys_root):
    try:
        paths = sorted((sys_root / "bus/pci/devices").iterdir())
    except OSError as error:
        return unknown("pci_inventory_unreadable", error), set()
    devices, modules = [], set()
    for path in paths:
        class_field = read_field(path / "class")
        try:
            kind = pci_kind(class_field["value"]) if class_field["status"] == "observed" else "unknown"
        except ValueError:
            kind = "unknown"
        if kind is None:
            continue
        module = _link_name(path / "driver/module")
        if module["status"] == "observed":
            modules.add(module["value"])
        devices.append({"pci_bdf": path.name, "kind": kind, "class": class_field,
                        "driver": _link_name(path / "driver"), "module": module,
                        "fields": {name: read_field(path / name) for name in
                                   ("vendor", "device", "revision", "subsystem_vendor", "subsystem_device",
                                    "vbios_version", "current_link_speed", "current_link_width")},
                        "firmware": unknown("active_firmware_not_observed"),
                        "selected_by_worker": unknown("inventory_only")})
    return {"status": "observed", "devices": devices}, modules


def _network_inventory(sys_root):
    try:
        paths = sorted((sys_root / "class/net").iterdir())
    except OSError as error:
        return unknown("network_inventory_unreadable", error)
    return {"status": "observed", "interfaces": [
        {"name": path.name, "pci_device": _link_name(path / "device"),
         "fields": {name: read_field(path / name) for name in ("operstate", "speed", "duplex")},
         "selected_transport": unknown("not_observed")} for path in paths]}


def _envelope(kind):
    return {"observation_schema": 1, "kind": kind, "scope": "runtime_facts_not_qualification",
            "runtime_verified": None, "qualification": "not_assessed",
            "namespace_verified": False, "worker_coverage": "not_assessed",
            "selected_transport": unknown("not_observed")}


def observe_host(*, etc_root=Path("/etc"), sys_root=Path("/sys")):
    """Call outside the container for host OS facts; this function cannot prove that boundary."""
    try:
        fields = parse_os_release((etc_root / "os-release").read_text())
        os_release = {"status": "observed" if {"ID", "VERSION_ID"} <= fields.keys() else "unknown", "fields": fields}
    except (OSError, UnicodeError, ValueError) as error:
        os_release = unknown("os_release_unreadable_or_invalid", error)
    pci, module_names = _pci_inventory(sys_root)
    module_names.update(("amdgpu", "nvidia", "cxi_core", "cxi_user"))
    uname = platform.uname()
    return {**_envelope("host"), "os_release": os_release,
            "kernel": {"system": uname.system, "release": uname.release,
                       "version": uname.version, "machine": uname.machine},
            "pci": pci, "network": _network_inventory(sys_root),
            "modules": [_module(sys_root / "module" / name) for name in sorted(module_names)]}


def observe_process(*, proc_root=Path("/proc")):
    """Observe only this caller; a CLI child cannot establish its parent's loaded libraries."""
    try:
        ticks = int((proc_root / "self/stat").read_text().rsplit(") ", 1)[1].split()[19])
        start = {"status": "observed", "value": ticks}
    except (OSError, UnicodeError, ValueError, IndexError) as error:
        start = unknown("process_start_unreadable", error)
    return {**_envelope("process"), "pid": os.getpid(), "pid_start_ticks": start,
            "python_executable": sys.executable, "libraries": observe_libraries(proc_root=proc_root),
            "executed_kernels": "not_observed"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("host", "process"))
    args = parser.parse_args(argv)
    value = observe_host() if args.kind == "host" else observe_process()
    json.dump(value, sys.stdout, sort_keys=True, allow_nan=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
