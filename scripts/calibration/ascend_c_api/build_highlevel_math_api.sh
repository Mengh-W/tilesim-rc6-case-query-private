#!/bin/bash
set -e
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || true

ROOT="$(cd "$(dirname "$0")" && pwd)"
SRC="$ROOT/kernels/highlevel_math_api.cpp"
OUT="$ROOT/build/highlevel_math_api.so"
mkdir -p "$ROOT/build"

DEVKIT=""
for cand in \
  "/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux" \
  "/usr/local/Ascend/ascend-toolkit/8.2.RC1.alpha003/aarch64-linux" \
  "/usr/local/Ascend/ascend-toolkit/8.2/aarch64-linux" \
  "${ASCEND_TOOLKIT_HOME}/aarch64-linux" \
  "${ASCEND_HOME_PATH}/aarch64-linux"; do
  if [ -d "$cand/asc/include" ]; then DEVKIT="$cand"; break; fi
done
if [ -z "$DEVKIT" ]; then
  for d in /usr/local/Ascend/ascend-toolkit/*/aarch64-linux; do
    [ -d "$d/asc/include" ] && DEVKIT="$d" && break
  done
fi
[ -z "$DEVKIT" ] && { echo "ERROR: cannot locate ASCENDC devkit"; exit 2; }

INC=" \
  -I${DEVKIT}/asc/include \
  -I${DEVKIT}/asc/include/adv_api \
  -I${DEVKIT}/asc/include/basic_api \
  -I${DEVKIT}/asc/include/c_api \
  -I${DEVKIT}/asc/include/aicpu_api \
  -I${DEVKIT}/asc/include/simt_api \
  -I${DEVKIT}/asc/include/utils \
  -I${DEVKIT}/asc/include/highlevel_api \
  -I${DEVKIT}/asc/impl/c_api \
  -I${DEVKIT}/tikcpp/tikcfw \
  -I${DEVKIT}/tikcpp/tikcfw/interface \
  -I${DEVKIT}/tikcpp/tikcfw/impl"

for cand in \
  "/usr/local/Ascend/cann-9.0.0/aarch64-linux/asc/impl/c_api" \
  "/usr/local/Ascend/cann-9.0.0-beta.1/aarch64-linux/asc/impl/c_api" \
  "${DEVKIT}/asc/impl/c_api"; do
  [ -d "$cand/instr_impl" ] && INC="$INC -I${cand}" && break
done

echo "[build_highlevel_math_api] DEVKIT=$DEVKIT"
bisheng -fPIC -shared -xcce --cce-aicore-arch=dav-c220-vec -O2 -std=c++17 \
  ${INC} "$SRC" -o "$OUT" 2>"$OUT.err.log" \
  && echo "OK $OUT" || { echo "BUILD_FAIL $SRC"; cat "$OUT.err.log"; exit 1; }
