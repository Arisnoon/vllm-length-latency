#!/usr/bin/env bash
# Resumable segmented download for slow/shared links.
# usage: _segmented_fetch.sh URL DEST TOTAL_BYTES [N_SEGMENTS]
# Each segment is fetched with its own HTTP range request and resumed on failure;
# segments are concatenated only after every one has its exact expected size.
#
# Called by scripts/_download.py (fetch) for files whose size is known, with 16 segments.
#
# Inputs:
#   URL          the file to download (fetched with HTTP range requests)
#   DEST         final path of the file
#   TOTAL_BYTES  its exact size in bytes
#   N_SEGMENTS   number of parallel segments (default 8)
# Outputs:
#   DEST         the complete file, moved into place only after its size has been checked
#   DEST.done    marker containing "ok"; _download.py skips the file when it exists
#   DEST.parts/  segment files seg_000, seg_001, ... while downloading; kept when the
#                script fails, so a rerun resumes them, and removed after success
#   DEST.tmp     the joined segments until the size check passes (left behind on a mismatch)
# Exit codes:
#   0  success ("done DEST <bytes> bytes" on stdout)
#   1  a segment still incomplete after 500 attempts, or a joined size other than TOTAL_BYTES
#   other non-zero codes come from a failing command (set -e), e.g. mkdir, cat or mv
set -euo pipefail
URL="$1"; DEST="$2"; TOTAL="$3"; N="${4:-8}"
PARTS="${DEST}.parts"
mkdir -p "$PARTS"
# bytes per segment, rounded up; the last segment is the shorter one
SEG=$(( (TOTAL + N - 1) / N ))

fetch_seg() {
  # segment i covers bytes i*SEG .. (i+1)*SEG-1, the last one clamped to the end of the file
  local i="$1" start=$(( $1 * SEG )) end=$(( ($1 + 1) * SEG - 1 ))
  (( end >= TOTAL )) && end=$(( TOTAL - 1 ))
  local want=$(( end - start + 1 )) f="$PARTS/seg_$(printf '%03d' "$i")"
  for attempt in $(seq 1 500); do
    # bytes of this segment already on disk, possibly from an earlier, interrupted run
    local have=0
    [[ -f "$f" ]] && have=$(stat -c %s "$f")
    (( have == want )) && return 0
    # more bytes than the range holds: the part is corrupt, start it again
    if (( have > want )); then rm -f "$f"; have=0; fi
    # fetch only the missing tail of the range and append it; a failed or stalled transfer
    # (below 1 byte/s for 120 s) is ignored here and retried on the next pass
    curl -sSL --fail --connect-timeout 30 --speed-limit 1 --speed-time 120 \
      -r "$(( start + have ))-${end}" "$URL" >> "$f" || true
    sleep 2
  done
  echo "segment $i failed" >&2; return 1
}

# one background job per segment, all in parallel; the script fails if any job fails
pids=()
for i in $(seq 0 $(( N - 1 ))); do fetch_seg "$i" & pids+=($!); done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
(( rc == 0 )) || { echo "some segments failed" >&2; exit 1; }
# the zero-padded names make the glob list the segments in byte order
cat "$PARTS"/seg_* > "${DEST}.tmp"
got=$(stat -c %s "${DEST}.tmp")
(( got == TOTAL )) || { echo "size mismatch: $got != $TOTAL" >&2; exit 1; }
mv "${DEST}.tmp" "$DEST"
echo ok > "${DEST}.done"
rm -rf "$PARTS"
echo "done $DEST $got bytes"
