#!/bin/sh
# Source scan for the standalone rule: building and running must not need CADO-NFS,
# msieve-s, any other tree outside this one, or Python. It works by allowlist where it
# can, because name patterns are easy to miss:
#   - the Makefile may use only the include, library and link flags listed below;
#   - every quoted #include in src/ and tests/ must resolve to a file in this tree;
#   - no home-directory paths, no dlopen, no Python on the build or test path.
# The clean-environment test (make check-clean-env) is the real check; this catches
# regressions early.
cd "$(dirname "$0")/.." || exit 1
status=0
fail() { echo "check-standalone: $1"; status=1; }

# 1. Include, library-path and library flags in the Makefile (comments skipped).
allowed='-Isrc -I$(BUILD) -Itests -lgmp -lm'
for flag in $(grep -v '^[[:space:]]*#' Makefile |
              grep -oE '(^|[[:space:]])-(I|L|l|isystem|iquote|Wl,|rpath|Xlinker)[^[:space:]]*' |
              tr -d ' \t' | sort -u); do
    case " $allowed " in
        *" $flag "*) ;;
        *) fail "Makefile flag $flag is not in the allowlist ($allowed)" ;;
    esac
done

# 2. Quoted includes must resolve inside the tree: next to the including file, under
#    src/ or tests/, or a header the Makefile generates in build/.
generated='source_hash.h'
for file in $(find src tests -type f \( -name '*.cpp' -o -name '*.cu' -o -name '*.h' -o -name '*.cuh' \)); do
    dir=$(dirname "$file")
    for inc in $(sed -n 's/^[[:space:]]*#[[:space:]]*include[[:space:]]*"\([^"]*\)".*/\1/p' "$file"); do
        case " $generated " in *" $inc "*) continue ;; esac
        if [ ! -f "$dir/$inc" ] && [ ! -f "src/$inc" ] && [ ! -f "tests/$inc" ]; then
            fail "$file includes \"$inc\", which is not in this tree"
        fi
    done
done

# 3. Paths outside the tree, runtime loading, and Python. The two scripts that police
#    the rule have to name what they look for or hide, so they are skipped.
scan() { # pattern, description, paths...
    pattern=$1 what=$2
    shift 2
    hits=$(grep -rnE "$pattern" "$@" 2>/dev/null |
        grep -v -e '^tests/check_standalone.sh:' -e '^tests/clean_env.sh:')
    if [ -n "$hits" ]; then
        fail "$what:"
        echo "$hits"
    fi
}
scan '/home/|~/|\$\(HOME\)|\$\{HOME\}|\$HOME|\.\./msieve|\.\./cado' 'path outside the tree' src tests Makefile
scan '(^|[^[:alnum:]_])(dlopen|dlsym|LoadLibrary)[[:space:]]*\(' 'runtime library loading' src
scan '(^|[^[:alnum:]_])python[0-9.]*([^[:alnum:]_.]|$)' 'Python on the build or test path' \
    Makefile $(find tests -name '*.sh')

[ $status -eq 0 ] && echo "check-standalone: clean"
exit $status
