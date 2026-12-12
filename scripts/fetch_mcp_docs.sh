#!/usr/bin/env bash
# Download the official MCP documentation into data/docs/mcp.
#
# The upstream repo keeps one copy of the docs and the spec per protocol version
# (e.g. 2025-06-18, 2025-11-25, draft). Indexing all of them would fill every top-k with
# near-duplicate passages, so we keep only the latest dated (stable) version, plus the
# unversioned community and registry pages. Design proposals (seps/) are left out.
set -euo pipefail

REPO_URL="https://github.com/modelcontextprotocol/modelcontextprotocol.git"
DEST="${1:-data/docs}/mcp"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Cloning docs from $REPO_URL ..."
git clone --quiet --depth 1 --filter=blob:none --sparse "$REPO_URL" "$TMP_DIR/repo"
git -C "$TMP_DIR/repo" sparse-checkout set docs
SRC="$TMP_DIR/repo/docs"

# Latest folder named like YYYY-MM-DD (skips "draft").
VERSION="$(find "$SRC/specification" -mindepth 1 -maxdepth 1 -type d -name '[0-9][0-9][0-9][0-9]-*' \
  -exec basename {} \; | sort | tail -n 1)"
echo "Latest stable protocol version: $VERSION"

rm -rf "$DEST"
mkdir -p "$DEST"
cp -R "$SRC/docs/$VERSION" "$DEST/docs"
cp -R "$SRC/specification/$VERSION" "$DEST/specification"
for extra in community registry; do
  [[ -d "$SRC/$extra" ]] && cp -R "$SRC/$extra" "$DEST/$extra"
done

count="$(find "$DEST" -type f \( -name '*.md' -o -name '*.mdx' \) | wc -l | tr -d ' ')"
echo "Done: $count Markdown files in $DEST"
