#!/bin/bash
# Fetch NCCL at the pinned release and apply image/nccl/series into image/nccl-source (ignored by git).
# The resulting tree must be the one spark-ds41f qualified on four Sparks.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
TAG=v2.32.3-1; COMMIT=12df1a11afad322be5a204a2db890161cbf8131d; TREE=bae6b6ad4d6c885814fc36115821dbd5232c4217
(cd nccl && sha256sum -c --quiet SHA256SUMS)
rm -rf nccl-source
git clone -q --depth 1 --branch "$TAG" https://github.com/NVIDIA/nccl.git nccl-source
cd nccl-source
[ "$(git rev-parse HEAD)" = "$COMMIT" ] || { echo "unexpected commit for $TAG"; exit 1; }
for p in $(grep -v '^#' ../nccl/series); do
  git -c user.name=build -c user.email=build@localhost am -q --committer-date-is-author-date "../nccl/$p"
done
[ "$(git rev-parse 'HEAD^{tree}')" = "$TREE" ] || { echo "patched tree differs from $TREE"; exit 1; }
rm -rf .git
echo "nccl-source ready ($TAG + $(grep -vc '^#' ../nccl/series) patches, tree $TREE)"
