#!/usr/bin/env bash
# Compare GitHub-hosted vs Blacksmith job durations across recent workflow runs.
#
# Usage: scripts/ci-compare.sh [WORKFLOW_FILE] [RUNS]
#   scripts/ci-compare.sh                 # last 10 runs of test.yml
#   scripts/ci-compare.sh publish.yml 5
#
# Job names carry the provider in parentheses, e.g. "test (blacksmith)" or
# "ci / test (github)", so jobs are grouped by name. Prints every job, then the
# average minutes per job name over successful jobs. Needs `gh` and `jq`.
set -euo pipefail

WORKFLOW="${1:-test.yml}"
RUNS="${2:-10}"

ids=$(gh run list --workflow "$WORKFLOW" --limit "$RUNS" --json databaseId --jq '.[].databaseId')
[ -n "$ids" ] || { echo "No runs found for $WORKFLOW"; exit 0; }

rows=$(for id in $ids; do
  gh run view "$id" --json jobs | jq -r --arg id "$id" '
    .jobs[]
    | select(.startedAt != null and .completedAt != null and .completedAt != "0001-01-01T00:00:00Z")
    | [$id, .name, .conclusion,
       (((.completedAt | fromdateiso8601) - (.startedAt | fromdateiso8601)) / 60 * 10 | round / 10)]
    | @tsv'
done)

echo "== Jobs (run, job, result, minutes) =="
printf '%s\n' "$rows" | column -t -s $'\t'

echo
echo "== Average minutes per job (successful only) =="
printf '%s\n' "$rows" | awk -F'\t' '$3 == "success" { s[$2] += $4; n[$2]++ }
  END { for (j in s) printf "%-45s %6.1f min  (n=%d)\n", j, s[j] / n[j], n[j] }' | sort
