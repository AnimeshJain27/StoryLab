# Source from the repository root before installing or importing dependencies.
storylab_drive="${STORYLAB_DRIVE:-/Volumes/Books+Docs}"
storylab_root="$(pwd -P)"
if ! mount | grep -Fq " on ${storylab_drive} (" || [ ! -w "$storylab_root" ] ||
    [ ! -f "$storylab_root/requirements.in" ]; then
    printf '%s\n' 'Mount the StoryLab drive and run this from the repository root.' >&2
    return 1
fi
case "$storylab_root/" in
    "$storylab_drive/"*) ;;
    *) printf '%s\n' 'The StoryLab checkout must be on the mounted drive.' >&2; return 1 ;;
esac
export LAB="${storylab_root}/.storylab"
mkdir -p "$LAB"/{data,checkpoints,runs,cache,tmp,release} || return 1
export HF_HUB_CACHE="$LAB/cache/hub"
export HF_XET_CACHE="$LAB/cache/xet"
export HF_DATASETS_CACHE="$LAB/cache/datasets"
export XDG_CACHE_HOME="$LAB/cache"
export PIP_CACHE_DIR="$LAB/cache/pip"
export TMPDIR="$LAB/tmp"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
if [ -f "$LAB/venv/bin/activate" ]; then
    source "$LAB/venv/bin/activate"
fi
