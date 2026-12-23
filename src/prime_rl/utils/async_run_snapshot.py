"""Immutable native source snapshots for the stock-async entrypoint."""

import os
import shutil
import subprocess
from pathlib import Path

from prime_rl.utils.checkpoint_observation import need, pin, read_json, write_new


def git(root, *arguments):
    return subprocess.check_output(["git", "-C", str(root), *arguments], stderr=subprocess.PIPE)


def tracked_source(root, *, prefix="native"):
    root = Path(root).resolve()
    need(Path(git(root, "rev-parse", "--show-toplevel").decode().strip()) == root, "Expected a native Git root")
    need(
        not git(root, "status", "--porcelain", "--untracked-files=all"),
        "Commit native source changes before preparation",
    )
    revision = git(root, "rev-parse", "HEAD").decode().strip()
    files, dependencies = {}, {}
    for row in git(root, "ls-files", "--stage", "-z").split(b"\0"):
        if not row:
            continue
        metadata, raw_name = row.split(b"\t", 1)
        mode, expected_commit, stage = metadata.decode().split()
        name = raw_name.decode()
        need(stage == "0", "Resolve native merge conflicts before preparation")
        path = root / name
        relative = str(Path(prefix) / name)
        need("__pycache__" not in path.parts and path.suffix != ".pyc", "Bytecode is not a native source input")
        if mode == "160000":
            need(path.is_dir(), f"Initialize native submodule: {name}")
            child = tracked_source(path, prefix=relative)
            need(child["revision"] == expected_commit, f"Native submodule revision differs: {name}")
            dependencies[relative] = child["revision"]
            dependencies.update(child["dependencies"])
            files.update(child["files"])
        elif mode == "120000":
            need(path.is_symlink(), f"Missing native source link: {name}")
            target = os.readlink(path)
            need(
                not Path(target).is_absolute() and path.resolve().is_relative_to(root),
                f"Native link escapes its source: {name}",
            )
            files[relative] = {"symlink": target}
        else:
            need(mode in ("100644", "100755"), f"Unsupported native Git mode: {mode}")
            files[relative] = {**pin(path), "executable": mode == "100755"}
    return {"revision": revision, "dependencies": dependencies, "files": files}


def verify_inventory(root, inventory, *, read_only):
    root = Path(root).resolve()
    actual = {str(path.relative_to(root.parent)) for path in root.rglob("*") if path.is_file() or path.is_symlink()}
    need(actual == set(inventory), "Frozen native source membership differs")
    if read_only:
        directories = [root, *(path for path in root.rglob("*") if path.is_dir() and not path.is_symlink())]
        need(all(not path.stat().st_mode & 0o222 for path in directories), "Frozen source directory is writable")
    for name, expected in inventory.items():
        relative = Path(name)
        need(
            relative.parts[0] == root.name and ".." not in relative.parts and not relative.is_absolute(),
            "Source inventory path escapes",
        )
        path = root.parent / relative
        need(path.resolve().is_relative_to(root), f"Frozen native link escapes: {name}")
        need("__pycache__" not in relative.parts and relative.suffix != ".pyc", "Frozen source contains bytecode")
        if "symlink" in expected:
            need(path.is_symlink() and os.readlink(path) == expected["symlink"], f"Frozen source link changed: {name}")
        else:
            need(
                pin(path) == {key: expected[key] for key in ("bytes", "sha256")}, f"Frozen source bytes changed: {name}"
            )
            need(bool(path.stat().st_mode & 0o111) == expected["executable"], f"Frozen source mode changed: {name}")
            need(not read_only or not path.stat().st_mode & 0o222, f"Frozen source file is writable: {name}")


def source_identity(root):
    root = Path(root).resolve()
    identity_path = root.parent / "SOURCE.json"
    if identity_path.is_file():
        identity = read_json(identity_path)
        need(identity["schema"] == "prime-rl-stock-async-source-v1", "Wrong frozen source schema")
        inventory_path = root.parent / "SOURCE-INVENTORY.json"
        need(pin(inventory_path) == identity["inventory"], "Frozen source inventory changed")
        files = read_json(inventory_path)
        verify_inventory(root, files, read_only=True)
        return {**identity, "files": files}
    return tracked_source(root)


def snapshot_source(root, destination, expected_revision):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    need(
        not destination.exists() and not destination.is_relative_to(root),
        "Use a fresh source snapshot outside the native checkout",
    )
    original = source_identity(root)
    need(original["revision"] == expected_revision, "Native revision differs from the selected recipe")
    destination.mkdir(parents=True)
    target = destination / "native"
    for name, expected in original["files"].items():
        relative = Path(name).relative_to("native")
        source, output = root / relative, target / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        if "symlink" in expected:
            output.symlink_to(expected["symlink"])
        else:
            shutil.copyfile(source, output)
            output.chmod(0o555 if expected["executable"] else 0o444)
    for directory in sorted(
        (path for path in target.rglob("*") if path.is_dir() and not path.is_symlink()), reverse=True
    ):
        directory.chmod(0o555)
    target.chmod(0o555)
    verify_inventory(target, original["files"], read_only=True)
    need(source_identity(root) == original, "Native source changed during snapshot")
    write_new(destination / "SOURCE-INVENTORY.json", original["files"])
    identity = {
        "schema": "prime-rl-stock-async-source-v1",
        "revision": original["revision"],
        "dependencies": original["dependencies"],
        "inventory": pin(destination / "SOURCE-INVENTORY.json"),
    }
    write_new(destination / "SOURCE.json", identity)
    (destination / "SOURCE-INVENTORY.json").chmod(0o444)
    (destination / "SOURCE.json").chmod(0o444)
    destination.chmod(0o555)
    return identity


def pythonpath(native, extra=()):
    native = Path(native)
    paths = [
        native / name
        for name in (
            "src",
            "packages/prime-rl-configs/src",
            "deps/pydantic-config/src",
            "deps/renderers",
            "deps/verifiers",
        )
    ]
    paths.extend(path for path in sorted((native / "envs").iterdir()) if path.is_dir())
    paths.extend(Path(path) for path in extra)
    return os.pathsep.join(map(str, paths))
