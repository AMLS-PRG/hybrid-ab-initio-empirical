#!/bin/bash
#
# run.sh - Set up and submit the diffusion simulations.
#
# Sweeps temperature from 300 K to 340 K in steps of 5 K, and for each
# temperature launches 5 independent simulations (seeds 1..5).
#
# For every (temperature, seed) pair it creates a folder  <T>K/<seed>/ ,
# copies in job.sh (with JOBNAME replaced) and simulate.py (with TEMPERATURE,
# SEED and REPO_ROOT replaced), and submits it with `sbatch job.sh`.
#
# At most MAX_CONCURRENT jobs are allowed in the SLURM queue at any time.
# Once the script has submitted the first batch it polls every POLL_INTERVAL
# seconds; each time a slot frees up it submits the next pending simulation.

set -euo pipefail

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
T_START=235          # first temperature (K)
T_END=355            # last temperature (K)
T_STEP=5             # temperature increment (K)
N_SIMS=10             # simulations (seeds) per temperature
MAX_CONCURRENT=15     # max jobs running/queued at the same time
POLL_INTERVAL=60     # seconds between queue checks

# Directory where this script (and the template files) live.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOB_TEMPLATE="$ROOT_DIR/job.sh"
PY_TEMPLATE="$ROOT_DIR/simulate.py"
# Repository root (substituted for REPO_ROOT in simulate.py).
REPO_ROOT="$(cd "$ROOT_DIR/../../../.." && pwd)"

for f in "$JOB_TEMPLATE" "$PY_TEMPLATE"; do
    [[ -f "$f" ]] || { echo "ERROR: template not found: $f" >&2; exit 1; }
done

# ---------------------------------------------------------------------------
# 1. Build the list of simulation directories (set up files, don't submit yet)
# ---------------------------------------------------------------------------
declare -a SIM_DIRS=()

for (( T=T_START; T<=T_END; T+=T_STEP )); do
    temp_dir="$ROOT_DIR/${T}K"
    mkdir -p "$temp_dir"

    for (( S=1; S<=N_SIMS; S++ )); do
        sim_dir="$temp_dir/$S"
        mkdir -p "$sim_dir"

        name="${T}K-${S}"

        # job.sh: replace JOBNAME with e.g. 300K-1
        sed "s/JOBNAME/${name}/g" "$JOB_TEMPLATE" > "$sim_dir/job.sh"

        # simulate.py: replace TEMPERATURE with the temperature, SEED with the seed
        sed -e "s/TEMPERATURE/${T}/g" \
            -e "s/SEED/${S}/g" \
            -e "s|REPO_ROOT|${REPO_ROOT}|g" \
            "$PY_TEMPLATE" > "$sim_dir/simulate.py"

        SIM_DIRS+=("$sim_dir")
    done
done

echo "Prepared ${#SIM_DIRS[@]} simulations."

# ---------------------------------------------------------------------------
# 2. Submit with a cap of MAX_CONCURRENT jobs in the queue
# ---------------------------------------------------------------------------
declare -a JOB_IDS=()

# Count how many of our submitted jobs are still pending/running.
count_active() {
    local active=0 jid
    for jid in "${JOB_IDS[@]:-}"; do
        [[ -z "$jid" ]] && continue
        if squeue -h -j "$jid" -o "%i" 2>/dev/null | grep -q .; then
            active=$(( active + 1 ))
        fi
    done
    echo "$active"
}

for sim_dir in "${SIM_DIRS[@]}"; do
    # Wait until there is a free slot.
    while (( $(count_active) >= MAX_CONCURRENT )); do
        echo "$(date '+%F %T')  $(count_active)/$MAX_CONCURRENT active, waiting ${POLL_INTERVAL}s..."
        sleep "$POLL_INTERVAL"
    done

    # Submit from inside the simulation folder.
    jid="$(cd "$sim_dir" && sbatch --parsable job.sh)"
    JOB_IDS+=("$jid")
    echo "$(date '+%F %T')  submitted ${sim_dir#$ROOT_DIR/}  (job $jid)"
done

echo "All ${#SIM_DIRS[@]} simulations submitted."
