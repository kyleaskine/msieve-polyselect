#!/bin/sh
# Run test programs, print a summary, and exit 1 if any failed.
fail=0
for t in "$@"; do
    "$t" || { echo "FAIL $t"; fail=$((fail + 1)); }
done
echo "$# test program(s), $fail failed"
[ "$fail" -eq 0 ]
