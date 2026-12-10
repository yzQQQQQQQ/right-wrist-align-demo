#!/usr/bin/env bash
set -eo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
for arg in "$@"; do
    case "$arg" in
        --roi-frac|--roi-frac=*)
            printf '%s\n' 'This entry point always uses the complete wrist image.' >&2
            exit 2
            ;;
    esac
done

source "${ROBOT_ENV_FILE:-$HOME/new_robot_wall75/robot_env.bash}"
sdk="${NATIVE_ARM_SDK:-$HOME/em_robot/em_robot_moveit2/src/moveit_native_python_sdk}"
export PYTHONPATH="$sdk${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1

exec /usr/bin/python3 app/wrist_record.py --step-mm 2 --tol-px 2 --roi-frac 0 0 1 1 "$@"
