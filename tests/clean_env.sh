#!/bin/sh
# Clean-environment smoke test (STANDALONE_PLAN.md, M0): copy the source tree, then
# build, test and run it in a user and mount namespace where the whole home directory
# is an empty tmpfs (so msieve-s, every CADO tree and every other checkout are gone),
# /mnt is empty (no Windows drives), and every python3 binary is masked. GMP, the CUDA
# toolkit and the GPU stay visible, because they are the project's dependencies.
#
#   sh tests/clean_env.sh            build, make test, make check-standalone, run polyselect
#   GPU=1 sh tests/clean_env.sh      also make test-gpu (checks the GPU is idle first)
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
work="$root/build/clean-env"
rm -rf "$work"
mkdir -p "$work"
# The tree as it would be checked out: no build outputs, no large fixtures, no .git.
tar -C "$root" --exclude=./build --exclude=./fixtures/large --exclude=./.git -cf - . |
    tar -C "$work" -xf -

unshare -rm sh -s "$work" "${GPU:-0}" <<'EOF'
set -e
work=$1 gpu=$2
# Move the copy to /mnt/work, then hide the home directory and /mnt's old contents.
mount -t tmpfs none /mnt
mkdir /mnt/work
mount --bind "$work" /mnt/work
mount -t tmpfs none "$HOME"
for p in /usr/bin/python3* /usr/local/bin/python3*; do
    if [ -e "$p" ]; then mount --bind /dev/null "$p"; fi
done
if python3 -c '' 2>/dev/null; then echo "clean-env: python3 still runs"; exit 1; fi
if [ -n "$(ls -A "$HOME")" ]; then echo "clean-env: home directory still visible"; exit 1; fi
echo "clean-env: home directory and python3 hidden; building in /mnt/work"
cd /mnt/work
make -j4
make test
make check-standalone
# Run the program itself, so runtime dependencies (a dlopen, an rpath) would show.
./build/polyselect --help > /dev/null
if [ "$gpu" = 1 ]; then make test-gpu; ./build/polyselect version; fi
echo "clean-env: ok"
EOF
