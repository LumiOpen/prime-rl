"""CPU fixture evidence for observation logic, not GPU or fabric qualification."""

import hashlib
import json
import os

import pytest

from prime_rl.utils import runtime_stack as runtime


def mapping_for(path, *, deleted=False):
    observed = path.stat()
    return {"start": 4096, "end": 8192, "permissions": "r-xp", "offset": 0,
            "device_major": os.major(observed.st_dev), "device_minor": os.minor(observed.st_dev),
            "inode": observed.st_ino, "path": str(path), "deleted": deleted}


def maps_line(mapping):
    return (f"{mapping['start']:x}-{mapping['end']:x} {mapping['permissions']} {mapping['offset']:08x} "
            f"{mapping['device_major']:02x}:{mapping['device_minor']:02x} {mapping['inode']} "
            f"{mapping['path']}{' (deleted)' if mapping['deleted'] else ''}\n")


def elf_file(tmp_path):
    path = tmp_path / "provider with spaces.so"
    path.write_bytes(b"\x7fELFfixture provider")
    return path


def test_maps_preserve_names_deletion_offsets_and_explicit_bad_rows():
    value = runtime.parse_maps(
        "1000-2000 r-xp 00000010 0a:02 42 /path with spaces/provider.so (deleted)\n"
        "2000-3000 rw-p 00000000 00:00 0\n"
        "4000-3000 r-xp 00000000 00:00 0\n"
        "bad header /private/path\n"
    )
    assert value["status"] == "unknown"
    assert value["malformed_lines"] == [3, 4]
    assert value["mappings"][0] == {
        "start": 4096, "end": 8192, "permissions": "r-xp", "offset": 16,
        "device_major": 10, "device_minor": 2, "inode": 42,
        "path": "/path with spaces/provider.so", "deleted": True,
    }
    assert value["mappings"][1]["path"] is None


def test_os_fields_do_not_execute_shell_or_retain_unselected_fields():
    assert runtime.parse_os_release(
        '# note\nID="sles"\nVERSION_ID="15.7"\nHOME_URL="https://example.invalid/secret"\n'
        "VARIANT_ID='$(touch NEVER)'\nBUILD_ID=42\n"
    ) == {"ID": "sles", "VERSION_ID": "15.7", "VARIANT_ID": "$(touch NEVER)", "BUILD_ID": "42"}


@pytest.mark.parametrize("text", ['ID="broken', "ID=sles\nID=ubuntu", "ID=two words", "ID=",
                                 'ID=""', "ID=''", 'VERSION_ID=""', "VERSION_ID=''", 'ID=" "'])
def test_invalid_os_identity_is_not_silently_accepted(text):
    with pytest.raises(ValueError):
        runtime.parse_os_release(text)


@pytest.mark.parametrize("value, kind", [("0x020000", "network"), ("0x030200", "display_or_accelerator"),
                                        ("0x120000", "display_or_accelerator"), ("0x010800", None)])
def test_device_classification_is_inventory_only(value, kind):
    assert runtime.pci_kind(value) == kind


def test_hash_fallback_pins_the_actual_mapped_inode(tmp_path):
    path = elf_file(tmp_path)
    result = runtime.mapped_file_identity(mapping_for(path), map_files=tmp_path / "unavailable")
    assert result["status"] == "observed"
    assert result["opened_via"] == "pathname"
    assert result["content_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert result["stat_inode"] == path.stat().st_ino
    assert "not_resident_or_executed" in result["scope"]


def test_replaced_path_does_not_hash_the_replacement(tmp_path):
    path = elf_file(tmp_path)
    mapping = mapping_for(path)
    path.rename(tmp_path / "original")
    path.write_bytes(b"\x7fELFreplacement")
    result = runtime.mapped_file_identity(mapping, map_files=tmp_path / "absent")
    assert result["reason"] == "mapped_inode_mismatch"
    assert "content_sha256" not in result


def test_deleted_mapping_never_falls_back_to_same_named_file(tmp_path):
    path = elf_file(tmp_path)
    mapping = mapping_for(path, deleted=True)
    assert runtime.mapped_file_identity(mapping, map_files=tmp_path / "absent")["reason"] == "deleted_mapping_unresolved"
    maps = tmp_path / "map_files"
    maps.mkdir()
    (maps / "1000-2000").symlink_to(path)
    result = runtime.mapped_file_identity(mapping, map_files=maps)
    assert result["status"] == "observed"
    assert result["opened_via"] == "map_files"


def test_missing_escaped_and_non_elf_objects_have_no_hash(tmp_path):
    path = elf_file(tmp_path)
    mapping = mapping_for(path)
    path.unlink()
    assert runtime.mapped_file_identity(mapping, map_files=tmp_path)["reason"] == "backing_file_unreadable"
    path.write_bytes(b"not an ELF: private mapped data")
    result = runtime.mapped_file_identity(mapping_for(path), map_files=tmp_path)
    assert result["status"] == "not_elf" and result["content_sha256"] is None
    escaped = tmp_path / "literal\\012.so"
    escaped.write_bytes(b"\x7fELFambiguous")
    assert runtime.mapped_file_identity(mapping_for(escaped), map_files=tmp_path)["reason"] == "backing_file_unreadable"


def test_permission_errors_are_typed_without_exception_text(tmp_path, monkeypatch):
    path = elf_file(tmp_path)

    def denied(*args):
        raise PermissionError("secret-bearing OS exception")

    monkeypatch.setattr(runtime.os, "open", denied)
    result = runtime.mapped_file_identity(mapping_for(path), map_files=tmp_path)
    assert result["status"] == "unknown"
    assert result["attempts"] == [{"source": source, "error_type": "PermissionError"}
                                  for source in ("map_files", "pathname")]
    assert "secret-bearing" not in json.dumps(result)


@pytest.mark.parametrize("mutation", ["append", "truncate"])
def test_mutation_during_hash_cannot_publish_content_identity(tmp_path, monkeypatch, mutation):
    path = elf_file(tmp_path)
    original_read = runtime.os.read
    mutated = False

    def read(descriptor, size):
        nonlocal mutated
        block = original_read(descriptor, size)
        if block and not mutated and (size > 4 if mutation == "append" else size == 4):
            mutated = True
            if mutation == "append":
                with path.open("ab") as stream:
                    stream.write(b" changed")
            else:
                path.write_bytes(b"")
        return block

    monkeypatch.setattr(runtime.os, "read", read)
    result = runtime.mapped_file_identity(mapping_for(path), map_files=tmp_path)
    assert result["reason"] == ("backing_file_changed_during_hash" if mutation == "append"
                                else "backing_file_truncated_during_hash")
    assert "content_sha256" not in result


def test_file_groups_are_hashed_once_and_rechecked(tmp_path):
    path = elf_file(tmp_path)
    mapping = mapping_for(path)
    other = {**mapping, "start": 8192, "end": 12288, "offset": 4096, "permissions": "r--p"}
    proc = tmp_path / "proc/self"
    proc.mkdir(parents=True)
    (proc / "maps").write_text(maps_line(mapping) + maps_line(other))
    result = runtime.observe_libraries(proc_root=tmp_path / "proc")
    assert result["status"] == "observed" and result["mapping_population_stable"]
    assert len(result["files"]) == 1
    assert len(result["files"][0]["mappings"]) == 2
    assert result["files"][0]["identity"]["status"] == "observed"


def test_mapping_disappearance_invalidates_retained_hash(tmp_path, monkeypatch):
    path = elf_file(tmp_path)
    proc = tmp_path / "proc/self"
    proc.mkdir(parents=True)
    (proc / "maps").write_text(maps_line(mapping_for(path)))
    original = runtime.mapped_file_identity

    def disappearing(mapping, **kwargs):
        result = original(mapping, **kwargs)
        (proc / "maps").write_text("")
        return result

    monkeypatch.setattr(runtime, "mapped_file_identity", disappearing)
    result = runtime.observe_libraries(proc_root=tmp_path / "proc")
    assert result["status"] == "unknown" and not result["mapping_population_stable"]
    assert result["files"][0]["identity"]["reason"] == "mapping_changed_or_recheck_unavailable"
    assert "content_sha256" not in result["files"][0]["identity"]


def test_unreadable_process_is_not_an_empty_success(tmp_path):
    value = runtime.observe_process(proc_root=tmp_path)
    assert value["libraries"]["status"] == value["pid_start_ticks"]["status"] == "unknown"
    assert value["runtime_verified"] is None
    assert value["worker_coverage"] == "not_assessed"


def test_empty_maps_and_unresolved_backing_objects_are_unknown(tmp_path):
    proc = tmp_path / "self"
    proc.mkdir()
    (proc / "maps").write_text("")
    assert runtime.observe_libraries(proc_root=tmp_path)["status"] == "unknown"
    path = elf_file(tmp_path)
    (proc / "maps").write_text(maps_line(mapping_for(path)))
    path.unlink()
    result = runtime.observe_libraries(proc_root=tmp_path)
    assert result["status"] == "unknown" and result["mapping_population_stable"]
    assert result["files"][0]["identity"]["status"] == "unknown"


@pytest.mark.parametrize("file_backed", [False, True])
def test_no_observed_elf_population_is_not_library_coverage(tmp_path, file_backed):
    proc = tmp_path / "self"
    proc.mkdir()
    if file_backed:
        path = tmp_path / "mapped-data"
        path.write_bytes(b"private data, not ELF")
        text = maps_line(mapping_for(path))
    else:
        text = "1000-2000 rw-p 00000000 00:00 0\n"
    (proc / "maps").write_text(text)
    result = runtime.observe_libraries(proc_root=tmp_path)
    assert result["status"] == "unknown" and result["mapping_population_stable"]
    assert all(row["identity"]["status"] != "observed" for row in result["files"])


@pytest.mark.parametrize("os_release", ['ID=""\nVERSION_ID="15.7"', 'ID="sles"\nVERSION_ID=""',
                                       "ID=sles", "VERSION_ID=15.7"])
def test_incomplete_host_os_identity_remains_unknown(tmp_path, os_release):
    (tmp_path / "os-release").write_text(os_release)
    result = runtime.observe_host(etc_root=tmp_path, sys_root=tmp_path)
    assert result["os_release"]["status"] == "unknown"
    assert result["runtime_verified"] is None
    assert result["qualification"] == "not_assessed"


def test_host_fixture_observes_driver_and_leaves_transport_firmware_unknown(tmp_path):
    etc = tmp_path / "etc"
    etc.mkdir()
    (etc / "os-release").write_text('ID="sles"\nVERSION_ID="15.7"\n')
    sys = tmp_path / "sys"
    device = sys / "bus/pci/devices/0000:01:00.0"
    device.mkdir(parents=True)
    (device / "class").write_text("0x020000\n")
    (device / "vendor").write_text("0x1590\n")
    module = sys / "module/cxi_core"
    module.mkdir(parents=True)
    (module / "version").write_text("fixture-1\n")
    driver = sys / "bus/pci/drivers/cxi"
    driver.mkdir(parents=True)
    (driver / "module").symlink_to(module)
    (device / "driver").symlink_to(driver)
    interface = sys / "class/net/hsn0"
    interface.mkdir(parents=True)
    (interface / "device").symlink_to(device)
    (interface / "operstate").write_text("up\n")
    for name, class_id in (("0000:02:00.0", "invalid"), ("0000:03:00.0", "0x010800")):
        other = sys / "bus/pci/devices" / name
        other.mkdir()
        (other / "class").write_text(class_id)
    result = runtime.observe_host(etc_root=etc, sys_root=sys)
    assert result["os_release"]["fields"] == {"ID": "sles", "VERSION_ID": "15.7"}
    nic = result["pci"]["devices"][0]
    assert nic["kind"] == "network" and nic["module"]["value"] == "cxi_core"
    assert nic["firmware"]["status"] == nic["selected_by_worker"]["status"] == "unknown"
    assert next(row for row in result["modules"] if row["name"] == "cxi_core")["fields"]["version"]["value"] == "fixture-1"
    assert result["network"]["interfaces"][0]["fields"]["operstate"]["value"] == "up"
    assert result["selected_transport"]["status"] == "unknown"
    assert result["namespace_verified"] is False
    assert len(result["pci"]["devices"]) == 2
    assert result["pci"]["devices"][1]["kind"] == "unknown"
    assert result["pci"]["devices"][1]["driver"]["status"] == "unknown"


def test_nonregular_backing_object_and_symlink_loop_remain_unknown(tmp_path):
    result = runtime.mapped_file_identity(mapping_for(tmp_path), map_files=tmp_path / "absent")
    assert result["reason"] == "not_regular_file"
    link = tmp_path / "loop"
    link.symlink_to(link)
    assert runtime._link_name(link)["status"] == "unknown"


def test_host_missing_interfaces_remain_unknown(tmp_path):
    result = runtime.observe_host(etc_root=tmp_path, sys_root=tmp_path)
    assert result["os_release"]["status"] == result["pci"]["status"] == result["network"]["status"] == "unknown"
    assert result["qualification"] == "not_assessed"


def test_cli_reports_only_calling_process_scope(capsys):
    runtime.main(["process"])
    result = json.loads(capsys.readouterr().out)
    assert result["pid"] == os.getpid()
    assert result["kind"] == "process" and result["namespace_verified"] is False
    assert result["executed_kernels"] == "not_observed"
    assert "environment" not in result
