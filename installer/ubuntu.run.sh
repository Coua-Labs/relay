#!/bin/sh
set -eu
umask 077
case "$(uname -m)" in x86_64) ;; *) echo 'SE-315 requires Ubuntu x86-64.'; exit 1;; esac
. /etc/os-release
if [ "$ID" != ubuntu ] || [ "$VERSION_ID" != 26.04 ]; then echo 'SE-315 requires Ubuntu 26.04.'; exit 1; fi
if ! command -v python3 >/dev/null; then
    echo 'Installing the Ubuntu Python runtime. Enter the sudo password if requested.'
    sudo apt-get update
    sudo apt-get install -y python3
fi
base="${XDG_DATA_HOME:-$HOME/.local/share}/se315"
bin="$HOME/.local/bin"
desktop="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
release="$(sha256sum "$0" | cut -c1-24)"
target="$base/releases/$release"
mkdir -p "$base/releases" "$bin" "$desktop"
if [ ! -f "$target/se315.py" ]; then
    stage="$(mktemp -d "$base/releases/.setup.XXXXXXXX")"
    trap 'rm -rf -- "$stage"' EXIT HUP INT TERM
    offset="$(awk '/^__SE315_PAYLOAD__$/{print NR+1; exit}' "$0")"
    tail -n "+$offset" "$0" | tar -xzf - -C "$stage"
    if ! mv -T "$stage" "$target"; then
        [ -f "$target/se315.py" ] || exit 1
        rm -rf -- "$stage"
    fi
    trap - EXIT HUP INT TERM
fi
shortcut="$(mktemp "$bin/.se315.XXXXXXXX")"
cat > "$shortcut" <<'EOF'
#!/bin/sh
set -eu
base="${XDG_DATA_HOME:-$HOME/.local/share}/se315"
IFS= read -r release < "$base/current"
if [ "${1:-}" = --desktop ]; then
    shift
    status=0
    python3 -E -s -u "$base/releases/$release/se315.py" "$@" || status=$?
    printf '\nPress Enter to close. Reopen SE-315 from Applications. '
    read -r answer || true
    exit "$status"
fi
exec python3 -E -s -u "$base/releases/$release/se315.py" "$@"
EOF
chmod 700 "$shortcut"
active="$(mktemp "$base/.current.XXXXXXXX")"
printf '%s\n' "$release" > "$active"
mv -f "$active" "$base/current"
mv -f "$shortcut" "$bin/se315"
cat > "$desktop/se315.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=SE-315
Comment=Set up or start SE-315 GPU training
Exec="$bin/se315" --desktop
Terminal=true
Categories=Education;Science;
EOF
exec "$bin/se315" "$@"
__SE315_PAYLOAD__
