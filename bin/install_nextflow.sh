#!/usr/bin/env bash
set -euo pipefail
dest="${1:?Usage: bash bin/install_nextflow.sh /path/to/bin/nextflow}"
[[ ! -e "$dest" && ! -L "$dest" ]] || { printf 'Destination already exists: %s\n' "$dest" >&2; exit 1; }
mkdir -p -- "$(dirname -- "$dest")"
temp="$(mktemp -- "${dest}.download.XXXXXXXX")"
trap 'rm -f -- "$temp"' EXIT
curl --fail --silent --show-error --location --retry 2 \
  https://github.com/nextflow-io/nextflow/releases/download/v25.10.9/nextflow-25.10.9-dist \
  -o "$temp"
echo "8f3e6efe3b700c298aedf45ba2d5ec0d17bd5f480362b1b46145ea6bfbe46987  $temp" | sha256sum --check --status
chmod 0755 "$temp"
mv --no-clobber -- "$temp" "$dest"
[[ ! -e "$temp" ]] || { printf 'Installation destination appeared during download\n' >&2; exit 1; }
