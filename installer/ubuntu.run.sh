#!/bin/sh
set -eu
RELAY_INSTALL_ROOT="${RELAY_INSTALL_ROOT:-${SE315_INSTALL_ROOT:-}}"
umask 077
case "$(uname -m)" in x86_64) ;; *) echo 'Relay requires Ubuntu x86-64.'; exit 1;; esac
. /etc/os-release
case "$VERSION_ID" in 22.04|24.04|26.04) ;; *) echo 'Relay requires Ubuntu 22.04, 24.04, or 26.04.'; exit 1;; esac
if [ "$ID" != ubuntu ]; then echo 'Relay requires Ubuntu 22.04, 24.04, or 26.04.'; exit 1; fi
base="${XDG_DATA_HOME:-$HOME/.local/share}/relay"
bin="$HOME/.local/bin"
desktop="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
if [ -n "${RELAY_INSTALL_ROOT:-}" ]; then
    base="$RELAY_INSTALL_ROOT/relay"
    bin="$RELAY_INSTALL_ROOT/bin"
    desktop="$RELAY_INSTALL_ROOT/applications"
fi
owned() {
    [ ! -L "$1" ] && [ -f "$1" ] && grep -qx '# Relay GPU desktop launcher' "$1"
}
release="$(sha256sum "$0" | cut -c1-24)"
target="$base/releases/$release"
if [ "$#" -eq 1 ] && [ "$1" = --uninstall ]; then
    if [ -e "$target" ]; then
        if [ -L "$base" ] || [ -L "$base/releases" ] || [ -L "$target" ] ||
           [ ! -f "$target/release.json" ] || [ ! -f "$target/relay_host.py" ]; then
            echo 'Uninstall requires a complete installation in the application directory.'; exit 1
        fi
        rm -rf -- "$target"
    fi
    if [ -f "$base/current" ] && [ "$(cat "$base/current")" = "$release" ]; then
        rm -f -- "$base/current"
        for path in "$bin/relay" "$bin/relay-desktop" "$desktop/relay-training.desktop"; do
            if owned "$path"; then rm -f -- "$path"; fi
        done
    fi
    exit 0
fi
find_python() {
    for cand in python3.13 python3.12 python3.11 python3; do
        if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; sys.exit(sys.version_info < (3, 11))' >/dev/null 2>&1; then
            command -v "$cand"
            return 0
        fi
    done
    return 1
}
relay_py="$(find_python || true)"
if [ -z "$relay_py" ]; then
    echo 'Installing the Ubuntu Python runtime. Enter the sudo password if requested.'
    sudo apt-get update
    sudo apt-get install -y python3
    relay_py="$(find_python || true)"
fi
if [ -z "$relay_py" ]; then
    echo 'Relay requires Python 3.11 or newer. Install python3.11 or newer without changing system python3, then retry.' >&2
    exit 1
fi
mkdir -p "$base/releases" "$bin" "$desktop"
for path in "$bin/relay-desktop" "$desktop/relay-training.desktop"; do
    if { [ -e "$path" ] || [ -L "$path" ]; } && ! owned "$path"; then
        echo "Another application owns $path. Choose a separate RELAY_INSTALL_ROOT." >&2
        exit 1
    fi
done
if [ ! -f "$target/relay_host.py" ]; then
    stage="$(mktemp -d "$base/releases/.setup.XXXXXXXX")"
    trap 'rm -rf -- "$stage"' EXIT HUP INT TERM
    offset="$(awk '/^__RELAY_PAYLOAD__$/{print NR+1; exit}' "$0")"
    tail -n "+$offset" "$0" | tar -xzf - -C "$stage"
    [ -f "$stage/relay_host.py" ] && [ -f "$stage/release.json" ]
    if ! mv -T "$stage" "$target"; then
        [ -f "$target/relay_host.py" ] || exit 1
        rm -rf -- "$stage"
    fi
    trap - EXIT HUP INT TERM
fi
shortcut="$(mktemp "$bin/.relay.XXXXXXXX")"
cat > "$shortcut" <<'EOF'
#!/bin/sh
# Relay GPU desktop launcher
set -eu
RELAY_INSTALL_ROOT="${RELAY_INSTALL_ROOT:-${SE315_INSTALL_ROOT:-}}"
base="${XDG_DATA_HOME:-$HOME/.local/share}/relay"
if [ -n "${RELAY_INSTALL_ROOT:-}" ]; then base="$RELAY_INSTALL_ROOT/relay"; fi
IFS= read -r release < "$base/current"
py=""
for cand in python3.13 python3.12 python3.11 python3; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; sys.exit(sys.version_info < (3, 11))' >/dev/null 2>&1; then
        py="$(command -v "$cand")"
        break
    fi
done
if [ -z "$py" ]; then
    echo 'Relay requires Python 3.11 or newer. Install python3.11 or newer without changing system python3, then retry.' >&2
    exit 1
fi
if [ "$#" -eq 0 ] || [ "${1:-}" = --gui ]; then
    exec "$py" -E -s -u "$base/releases/$release/gui.py" "$@"
fi
case "${1:-}" in
    --json|--state-dir|--version|-V|doctor|ui|status|devices|jobs|runtime|-h|--help)
        exec "$py" -E -s -u "$base/releases/$release/cli.py" "$@"
        ;;
esac
exec "$py" -E -s -u "$base/releases/$release/relay_host.py" "$@"
EOF
chmod 700 "$shortcut"
active="$(mktemp "$base/.current.XXXXXXXX")"
printf '%s\n' "$release" > "$active"
mv -f "$active" "$base/current"
mv -f "$shortcut" "$bin/relay-desktop"
if owned "$bin/relay" || { [ ! -e "$bin/relay" ] && [ ! -L "$bin/relay" ]; }; then
    alias_file="$(mktemp "$bin/.relay.XXXXXXXX")"
    cp "$bin/relay-desktop" "$alias_file"
    chmod 700 "$alias_file"
    mv -f "$alias_file" "$bin/relay"
fi
cat > "$desktop/relay-training.desktop" <<EOF
# Relay GPU desktop launcher
[Desktop Entry]
Type=Application
Name=Relay
Comment=Set up or start Relay GPU training
Exec="$bin/relay-desktop"
Terminal=false
Categories=Education;Science;
EOF
if [ "$#" -eq 1 ] && [ "$1" = --install-only ]; then exit 0; fi
exec "$bin/relay-desktop" "$@"
__RELAY_PAYLOAD__
