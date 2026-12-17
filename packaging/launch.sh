#!/bin/bash
set -euo pipefail

action='@ACTION@'
release='@RELEASE@'
install_id='@INSTALL_ID@'
source_sha='@SOURCE_SHA256@'
uv_url='@UV_URL@'
uv_sha='@UV_SHA256@'
python_version='@PYTHON_VERSION@'

fail() { printf '%s\n' "$*" >&2; exit 1; }

platform="$(uname -s):$(uname -m)"
if [[ "$platform" != '@ARCHITECTURE@' ]]; then
    fail "This command is for @ARCHITECTURE@, but this computer reports $platform."
fi

if [[ "$platform" == Darwin:* ]]; then
    default_home="$HOME/Library/Application Support/Image Classifier Lab"
    hash_file() { shasum -a 256 "$1"; }
else
    default_home="${XDG_DATA_HOME:-$HOME/.local/share}/image-classifier-lab"
    hash_file() { sha256sum "$1"; }
fi

data="${IMAGE_CLASSIFIER_LAB_LOCAL_HOME:-$default_home}"
while [[ "$data" != / && "$data" == */ ]]; do data="${data%/}"; done
[[ "$data" == /* && ! -L "$data" ]] || fail "Unsafe lab data directory: $data"
if [[ "$action" == uninstall && "$#" != 0 && ( "$#" != 1 || "${1:-}" != --yes ) ]]; then
    fail 'Usage: uninstall [--yes]'
fi
legacy_allowed=false
if [[ "$data" == "$default_home" ]]; then legacy_allowed=true; fi
created=false
if [[ ! -e "$data" ]]; then
    if [[ "$action" == uninstall ]]; then
        printf 'Image Classifier Lab is not installed here.\n'
        exit 0
    fi
    mkdir -p -- "$(dirname -- "$data")"
    mkdir -- "$data"
    created=true
fi
data="$(cd "$data" && pwd -P)"
[[ "$data" != / && "$data" != "$(cd "$HOME" && pwd -P)" ]] \
    || fail "Unsafe lab data directory: $data"

empty_data() (
    shopt -s dotglob nullglob
    for entry in "$data"/*; do
        [[ "$entry" == "${1:-}" ]] || return 1
    done
    return 0
)

has_legacy_install() {
    local prior
    [[ "$legacy_allowed" == true && ! -L "$data/installs" ]] || return 1
    for prior in "$data"/installs/v*; do
        if [[ ! -L "$prior" && -f "$prior/source/main.py" \
              && -f "$prior/source/image_classifier_lab/ui.py" \
              && -f "$prior/source/packaging/launcher.py" ]]; then return 0; fi
    done
    return 1
}

marker="$data/.image-classifier-lab"
operation="$data/.operation.lock"
if ! mkdir "$operation" 2>/dev/null; then
    # Only the process that removes the stale PID file can reclaim its lock.
    busy="The lab may be running. Close it before trying again. Lock: $operation"
    [[ -d "$operation" && ! -L "$operation" ]] || fail "$busy"
    (
        shopt -s dotglob
        owners=("$operation"/*)
        [[ "${#owners[@]}" == 1 && -f "${owners[0]}" && ! -L "${owners[0]}" ]] || fail "$busy"
        pid="${owners[0]##*/}"
        [[ "$pid" =~ ^[1-9][0-9]{0,8}$ ]] || fail "$busy"
        # ps can see a live PID even if the current user cannot signal it.
        if kill -0 "$pid" 2>/dev/null || ps -p "$pid" -o pid= >/dev/null; then fail "$busy"; fi
        rm -- "${owners[0]}" && rmdir "$operation" && mkdir "$operation" || fail "$busy"
    )
fi
: > "$operation/$$"

install="$data/installs/$install_id"
source="$install/source"
venv="$install/venv"
runtime="$data/runtime"
ready="$install/ready"
lock="$install/setup.lock"
setup=
prune=false
uninstalled=false

is_installed() {
    [[ -x "$venv/bin/python" && -f "$source/packaging/launcher.py" && -f "$ready" \
       && "$(cat "$ready")" == "$source_sha" ]]
}

verify_checksum() {
    local file="$1" digest="$2" actual
    actual="$(hash_file "$file")"
    if [[ "${actual%% *}" != "$digest" ]]; then
        printf 'Checksum mismatch for %s. The file was not used.\n' "$file" >&2
        return 1
    fi
}

clean_setup() {
    if [[ -n "$setup" ]]; then
        (cd "$lock" && rm -rf -- work)
        rmdir "$lock"
        setup=
    fi
}

cleanup() {
    local status=$?
    clean_setup
    rm -f -- "$operation/$$"
    rmdir "$operation"
    if [[ "$prune" == true ]] && empty_data; then rmdir "$data"; fi
    if [[ "$uninstalled" == true ]]; then printf 'Image Classifier Lab was uninstalled.\n'; fi
    if (( status != 0 )) && [[ "$action" == launch ]]; then
        printf 'Setup did not finish. Check the error above, then run this launcher again.\n' >&2
        if [[ -t 0 && "${1:-}" != --headless ]]; then read -r -p 'Press Return to close. ' _ || true; fi
    fi
    return "$status"
}
trap 'cleanup "$@"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

ownership=
managed=(installs python cache runtime)
if [[ -f "$marker" && ! -L "$marker" ]]; then
    ownership="$(cat "$marker")"
elif [[ ! -e "$marker" && ! -L "$marker" ]]; then
    if [[ "$action" == uninstall ]]; then
        has_managed=false
        for entry in "${managed[@]}"; do
            if [[ -e "$data/$entry" || -L "$data/$entry" ]]; then has_managed=true; fi
        done
        if [[ "$has_managed" == false ]]; then
            printf 'Image Classifier Lab is not installed here.\n'
            exit 0
        fi
    fi
    if empty_data "$operation"; then
        ownership=existing
        if [[ "$created" == true ]]; then ownership=created; fi
    elif has_legacy_install; then
        ownership=legacy
    fi
fi
case "$ownership" in
    created|existing|legacy) ;;
    *) fail "Cannot verify that Image Classifier Lab owns $data. No files were removed." ;;
esac
for entry in "${managed[@]}"; do
    if [[ -L "$data/$entry" || ( -e "$data/$entry" && ! -d "$data/$entry" ) ]]; then
        fail "Unexpected item at $data/$entry. No files were removed."
    fi
done

if [[ "$action" == uninstall ]]; then
    printf 'Remove all Image Classifier Lab installs and private caches from:\n%s\n' "$data"
    printf 'The downloaded bundle and files you saved elsewhere will be kept.\n'
    if [[ "${1:-}" != --yes ]]; then
        read -r -p 'Continue? [y/N] ' response || response=
        case "$response" in [yY]|[yY][eE][sS]) ;; *) printf 'Cancelled.\n'; exit 0 ;; esac
    fi
    if [[ "$ownership" == legacy ]]; then
        for entry in "$data"/installs/*/setup.lock; do
            [[ ! -e "$entry" ]] || fail "Close the older installer before uninstalling: $entry"
        done
    fi
fi

if [[ ! -e "$marker" ]]; then printf '%s\n' "$ownership" > "$marker"; fi

if [[ "$action" == uninstall ]]; then
    (cd "$data" && rm -rf -- "${managed[@]}")
    rm -f -- "$marker"
    if [[ "$ownership" != existing ]]; then prune=true; fi
    uninstalled=true
    exit 0
fi

if ! is_installed; then
    mkdir -p "$install"
    if ! mkdir "$lock"; then
        printf 'Cannot start setup. If no installer is running, check or remove the lock: %s\n' "$lock" >&2
        exit 1
    fi
    setup="$lock/work"
    if ! is_installed; then
        rm -f -- "$ready"
        mkdir "$setup"
        mkdir -p "$source"
        printf 'Installing Image Classifier Lab %s. The first launch needs internet access.\n' "$release"
        launcher_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
        app_zip="$launcher_dir/app.zip"
        if [[ ! -f "$app_zip" ]]; then
            printf 'app.zip is missing. Extract the entire download and keep app.zip beside the launcher.\n' >&2
            exit 1
        fi
        verify_checksum "$app_zip" "$source_sha"
        unzip -oq "$app_zip" -d "$source"
        curl --fail --silent --show-error --location --retry 2 --connect-timeout 15 \
            --proto '=https' --proto-redir '=https' --output "$setup/uv.tar.gz" "$uv_url"
        verify_checksum "$setup/uv.tar.gz" "$uv_sha"
        tar -xzf "$setup/uv.tar.gz" -C "$setup" --strip-components=1
        TMPDIR="$setup" UV_PYTHON_INSTALL_DIR="$data/python" UV_CACHE_DIR="$data/cache" \
            UV_PROJECT_ENVIRONMENT="$venv" "$setup/uv" sync --project "$source/packaging" \
            --frozen --no-build --managed-python --python "$python_version"
        (cd "$source" && "$venv/bin/python" packaging/launcher.py --check --runtime-home "$runtime")
        printf '%s\n' "$source_sha" > "$ready"
    fi
    clean_setup
fi

printf 'Starting Image Classifier Lab %s. Press Ctrl+C to stop.\n' "$release"
cd "$source"
exec "$venv/bin/python" packaging/launcher.py --runtime-home "$runtime" --release-lock "$@"
