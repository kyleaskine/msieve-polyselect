#!/bin/sh
# Writes trans_old.h and trans_short_old.h beside this script: the transforms as of the
# given commit (default the one before the record-step change), in namespace oldv, so
# trans_ab.cpp can run them beside the working tree's.
set -e
rev=${1:-f186ec0}
out=$(cd "$(dirname "$0")" && pwd)
cd "$(git -C "$out" rev-parse --show-toplevel)"
for f in trans trans_short; do
    git show "$rev:src/stage1/$f.h" |
        sed -e 's/^namespace ps {/namespace oldv {/' \
            -e 's/^}} \/\/ namespace ps::s1/}} \/\/ namespace oldv::s1/' \
            -e 's/#include "stage1\/trans.h"/#include "trans_old.h"/' > "$out/${f}_old.h"
done
echo "wrote $out/trans_old.h $out/trans_short_old.h from $rev"
