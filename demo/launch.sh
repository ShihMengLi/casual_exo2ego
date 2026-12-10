#!/usr/bin/env bash
set -euo pipefail
demo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
package=${CASUAL_EXO2EGO_PACKAGE:-$(dirname -- "$demo")}

: "${CONDA_PREFIX:?Activate the casual_exo2ego Conda environment from the README first}"
export CASUAL_EXO2EGO_PACKAGE="$(realpath -- "$package")"
export CASUAL_EXO2EGO_DEMO_WORK="${CASUAL_EXO2EGO_DEMO_WORK:-${TMPDIR:-/tmp}/casual-exo2ego-demo-$UID}"
umask 077
mkdir -p -- "$CASUAL_EXO2EGO_DEMO_WORK"
export CASUAL_EXO2EGO_DEMO_WORK="$(realpath -- "$CASUAL_EXO2EGO_DEMO_WORK")"
export PYTHONPATH="$CASUAL_EXO2EGO_PACKAGE/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export GRADIO_ANALYTICS_ENABLED=False
exec "$CONDA_PREFIX/bin/python" -B "$demo/app.py" "$@"
