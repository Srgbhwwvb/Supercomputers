#!/bin/bash
set -eo pipefail
job=$1
while :; do
    status=$(bjobs -a -noheader -o stat "$job" 2>/dev/null | awk 'NF {print $1; exit}') || status=''
    case "$status" in
        DONE) exit 0 ;;
        EXIT|ZOMBI) printf 'JOB %s FAILED: %s\n' "$job" "$status"; exit 1 ;;
        PEND|RUN|PSUSP|USUSP|SSUSP|WAIT|PROV) printf 'JOB %s: %s\n' "$job" "$status" ;;
        *)
            # Support older LSF versions without custom output fields.
            status=$(bjobs -a "$job" 2>/dev/null | awk 'NR==2 {print $3}') || status=''
            case "$status" in
                DONE) exit 0 ;;
                EXIT|ZOMBI) exit 1 ;;
                PEND|RUN|PSUSP|USUSP|SSUSP|WAIT|PROV) printf 'JOB %s: %s\n' "$job" "$status" ;;
                *) printf 'Cannot determine job %s status. Run: bjobs -a %s\n' "$job" "$job"; exit 1 ;;
            esac ;;
    esac
    sleep 10
done
