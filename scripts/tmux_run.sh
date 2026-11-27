#!/usr/bin/env bash
# Run a long job in a tmux window so it survives editor/SSH disconnects.
#
#   scripts/tmux_run.sh <name> <command ...>
#
# Creates tmux session "lenlat" if needed and runs the command in a window called
# <name>. Output is appended to logs/<name>.log and the exit code is written to
# logs/<name>.exit when the job finishes. Watch it with:  tmux attach -t lenlat
#
# Inputs:
#   <name>         tmux window name and file stem under logs/; a plain name (no quotes or
#                  slashes): it becomes part of file names and is pasted inside single
#                  quotes into the generated job script
#   <command ...>  the command line to run; it runs from the repository root
# Outputs:
#   logs/<name>.job.sh  the generated wrapper script (git-ignored), rewritten each time
#   logs/<name>.log     appended: a start line, the command's stdout and stderr, an exit line
#   logs/<name>.exit    the command's exit status; deleted at start, so it exists only
#                       once the job has finished
# Exit codes:
#   0         the tmux window was started; the job then runs on its own, its status goes
#             to logs/<name>.exit, and the window stays open in a shell afterwards
#   non-zero  failure before that (set -e), e.g. no <name> given or tmux not available
set -euo pipefail
NAME="$1"; shift
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION="lenlat"
mkdir -p "$ROOT/logs"
# a stale .exit from an earlier job with the same name would look like this job had finished
rm -f "$ROOT/logs/$NAME.exit"
JOB="$ROOT/logs/$NAME.job.sh"
# Write the wrapper script. Escaped \$ (and \") reach the job script literally, so $(date)
# and $rc are evaluated when the job runs; $ROOT, $NAME and $* are filled in now. The
# command words ($*) are joined with spaces and parsed again by bash, so arguments
# containing spaces or shell characters need an extra level of quoting.
{
  echo '#!/usr/bin/env bash'
  echo "cd '$ROOT'"
  echo "echo \"=== \$(date '+%F %T') start: $*\" >> 'logs/$NAME.log'"
  echo "{ $* ; } 2>&1 | tee -a 'logs/$NAME.log'"
  # PIPESTATUS[0]: the exit status of the command itself, not of tee
  echo 'rc=${PIPESTATUS[0]}'
  echo "echo \"=== \$(date '+%F %T') exit \$rc\" >> 'logs/$NAME.log'"
  echo "echo \$rc > 'logs/$NAME.exit'"
} > "$JOB"
chmod +x "$JOB"
# First job: create the detached session with this window; later jobs: add a window.
# "exec bash" keeps the window open after the job, so its output can still be read.
if ! tmux has-session -t "$SESSION" 2>/dev/null; then
  tmux new-session -d -s "$SESSION" -n "$NAME" "bash '$JOB'; exec bash"
else
  tmux new-window -d -t "$SESSION" -n "$NAME" "bash '$JOB'; exec bash"
fi
echo "started '$NAME' in tmux session '$SESSION' (log: logs/$NAME.log)"
