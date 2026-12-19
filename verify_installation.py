"""Measure clean installs and upgrades in isolated Windows and WSL profiles."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def bytes_in(path):
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file() and not file.is_symlink())


def timed(command, **kwargs):
    start = time.perf_counter()
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=180, **kwargs)
    return time.perf_counter() - start, result.stdout


def windows(args):
    install = args.output / "windows-clean"
    state = args.output / "windows-state"
    state.mkdir()
    env = dict(os.environ, RELAY_INSTALL_ROOT=str(install))
    installer = args.package / "Relay-Setup.exe"
    clean, _ = timed([str(installer), "--install-only"], env=env)
    fresh = next((install / "releases").iterdir())
    footprint = bytes_in(fresh)
    install = args.output / "windows-upgrade"
    env["RELAY_INSTALL_ROOT"] = str(install)
    retained = install / "releases" / args.windows_prior.name
    assert retained != fresh
    shutil.copytree(args.windows_prior, retained)
    unrelated = install / "dataset.txt"
    unrelated.write_text("kept", encoding="utf-8")
    checkpoint = state / "training-state.txt"
    checkpoint.write_text("prior training data", encoding="utf-8")
    upgrade, _ = timed([str(installer), "--install-only"], env=env)
    fresh = install / "releases" / fresh.name
    assert fresh.is_dir()
    warm, _ = timed([str(installer), "--install-only"], env=env)
    start = time.perf_counter()
    process = subprocess.Popen([str(fresh / "python/python.exe"), "-X", "utf8", str(fresh / "gui.py"),
                                "--serve", "--state-dir", str(state)], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        until = start + 25
        while not (state / "gui-service.json").is_file():
            if time.perf_counter() >= until or process.poll() is not None:
                raise RuntimeError("Installed Windows controller did not become ready.")
            time.sleep(.025)
        startup = time.perf_counter() - start
    finally:
        process.terminate()
        process.wait(timeout=10)
    uninstall, _ = timed([str(installer), "--uninstall"], env=env)
    assert not fresh.exists() and retained.is_dir() and unrelated.read_bytes() == b"kept"
    assert checkpoint.read_bytes() == b"prior training data"
    return dict(clean_seconds=clean, installed_release_bytes=footprint, upgrade_seconds=upgrade, repeat_install_seconds=warm,
                controller_startup_seconds=startup, uninstall_seconds=uninstall,
                seeded_prior_release_preserved=True, state_and_unrelated_files_preserved=True)


def ubuntu(args):
    prefix = ["wsl.exe", "-d", args.distro, "--exec"]
    def linux_path(path):
        return subprocess.check_output([*prefix, "wslpath", "-a", path.as_posix()], text=True, encoding="utf-8").strip()
    package = linux_path(args.package / "Relay-Ubuntu-x64.run")
    old = linux_path(args.old_release / "SE315-Ubuntu-x64.run")
    script = r'''
set -eu
package="$1"; old="$2"
app="$(mktemp -d /tmp/se315-install-audit.XXXXXXXX)"
export RELAY_INSTALL_ROOT="$app"
clock() { date +%s%N; }
start="$(clock)"; sh "$package" --install-only; finish="$(clock)"
echo "clean_ns=$((finish-start))"
current="$(cat "$app/relay/current")"
echo "app_bytes=$(du --apparent-size -sb "$app/relay/releases/$current" | cut -f1)"
old_release="$(sha256sum "$old" | cut -c1-24)"
old_dir="$app/relay/releases/$old_release"
mkdir -p "$old_dir"
offset="$(awk '/^__SE315_PAYLOAD__$/{print NR+1; exit}' "$old")"
tail -n "+$offset" "$old" | tar -xzf - -C "$old_dir"
printf '%s\n' "$old_release" > "$app/relay/current"
printf '%s\n' preserved > "$app/checkpoint.fixture"
start="$(clock)"; sh "$package" --install-only; finish="$(clock)"
echo "upgrade_ns=$((finish-start))"
test "$(cat "$app/relay/current")" = "$current"
test -f "$old_dir/se315.py"
start="$(clock)"; "$app/bin/relay" --help >/dev/null; finish="$(clock)"
echo "entrypoint_ns=$((finish-start))"
start="$(clock)"; sh "$package" --uninstall; finish="$(clock)"
echo "uninstall_ns=$((finish-start))"
test ! -e "$app/bin/relay"
test ! -e "$app/applications/relay-training.desktop"
test ! -e "$app/relay/releases/$current"
test -f "$app/checkpoint.fixture" && test -f "$old_dir/se315.py"
echo 'preserved=true'
echo "isolated_path=$app"
'''
    result = subprocess.run([*prefix, "sh", "-s", "--", package, old],
                            input=script.encode("utf-8"), capture_output=True, timeout=180)
    stdout = result.stdout.decode("utf-8")
    if result.returncode:
        raise RuntimeError(stdout + result.stderr.decode("utf-8", errors="replace"))
    records = dict(line.split("=", 1) for line in stdout.splitlines() if "=" in line)
    return dict(scope="Ubuntu 26.04 WSL2", installed_release_bytes=int(records["app_bytes"]),
                clean_seconds=int(records["clean_ns"])/1e9, upgrade_seconds=int(records["upgrade_ns"])/1e9,
                entrypoint_seconds=int(records["entrypoint_ns"])/1e9, uninstall_seconds=int(records["uninstall_ns"])/1e9,
                state_and_seeded_prior_release_preserved=records["preserved"] == "true")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("package", "windows-prior", "old-release", "output"):
        parser.add_argument("--"+field, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--distro", default="SE315-Ubuntu-Cold-Test")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    checks = {}
    for line in (args.package / "SHA256SUMS.txt").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        artifact = args.package / name
        with artifact.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
        checks[name] = artifact.stat().st_size
    report = dict(packages=checks, windows=windows(args))
    output = args.output / "installers.json"
    output.write_text(json.dumps(report, indent=2)+"\n")
    report["ubuntu"] = ubuntu(args)
    output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
