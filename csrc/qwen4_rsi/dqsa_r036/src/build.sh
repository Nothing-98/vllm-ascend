#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
CANN=$(ls -d /usr/local/Ascend/cann-9.3*/aarch64-linux | head -n 1)
echo "[BUILD_V13] CANN=${CANN}"


COMMON_FLAGS="--cce-aicore-arch=dav-c220 -x cce -O3 -std=c++17 -shared -fPIC \
  -I$CANN/include \
  -I$CANN/include/ascendc/basic_api \
  -I$CANN/include/ascendc/basic_api/interface \
  -I$CANN/include/ascendc/basic_api/impl \
  -I$CANN/include/ascendc/highlevel_api \
  -I$CANN/tikcpp/tikcfw \
  -I$CANN/tikcpp/tikcfw/interface \
  -I$CANN/tikcpp/tikcfw/impl \
  -L$CANN/lib64 -lruntime -lascendcl"

for f in "$@";do bisheng $COMMON_FLAGS src/$f.cpp -o lib/$f.so;done
