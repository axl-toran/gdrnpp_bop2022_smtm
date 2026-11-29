#!/usr/bin/env bash
# Put the files that are not in git in place: raw wrist RGB + depth of the test session and the v4 network weights.
#   SMMT_BUNDLE_URL=<url of smmt_v4_release_large_20261126.tar> bash fetch_large_files.sh   # download, verify SHA256, extract
#   bash fetch_large_files.sh --tar /path/to/smmt_v4_release_large_20261126.tar              # already downloaded
#   bash fetch_large_files.sh --local <recording dir> <weights dir>                           # link an existing recording
#                                                                                              # (cam0_rgb/, cam0_depth/) + copy *.pth
set -euo pipefail
cd "$(dirname "$0")"
NAME=smmt_v4_release_large_20261126.tar
SHA=2480e23edbb18c22ea3fbb28e15f3688e98042fff1494e3ce56aa1ef0ea82622
SES=data/session_20261126_201852
case "${1:-}" in
  --local)
    REC=${2:?recording dir}; W=${3:?weights dir}
    ln -sfn "$(realpath "$REC")/cam0_rgb" "$SES/cam0_rgb"; ln -sfn "$(realpath "$REC")/cam0_depth" "$SES/cam0_depth"
    cp --update=none "$W"/*.pth smmt_pose_v4/weights/ ;;
  --tar)
    TAR=${2:?tar path}; echo "$SHA  $TAR" | sha256sum -c -; tar xf "$TAR" ;;
  *)
    URL=${SMMT_BUNDLE_URL:?set SMMT_BUNDLE_URL to the bundle URL (ask the maintainer), or use --tar / --local}
    if [ ! -f "$NAME" ]; then curl -fL -C - -o "$NAME.part" "$URL"; mv "$NAME.part" "$NAME"; fi
    echo "$SHA  $NAME" | sha256sum -c -; tar xf "$NAME"; echo "extracted; you can delete $NAME" ;;
esac
( cd smmt_pose_v4 && sha256sum -c SHA256SUMS --ignore-missing --quiet ) && echo "weights OK"
echo "rgb frames: $(ls $SES/cam0_rgb | wc -l) (expect 4503), depth frames: $(ls $SES/cam0_depth | wc -l) (expect 4500)"
