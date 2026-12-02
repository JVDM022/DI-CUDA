# Recover a failed phase without duplicating the other phase

The example below is specific to the observed run `di-debfd5dcc2dd`:
failed phase 31985902, other phase 31985903, blocked merge 31985904.
It requests 128 GB for the replacement. That is a trial allocation, not a
verified peak memory requirement. It recomputes the failed phase; retained shards
are not automatically resumed. Check the other phase's current status first:

```bash
sacct -j 31985902,31985903,31985904 --format=JobID,State%20,ExitCode
```

If the other phase failed too, stop: both phases need recovery. If it is pending,
running, or completed successfully, preserve it. It has already been updated to
128 GB in this incident.

Run the following once on Kamiak. It retrieves and verifies the original merge
script before submitting anything. If Slurm no longer retains that script,
stop and recover the original merge command from the saved run details instead
of guessing phase IDs. The subshell stops on errors. It prints accepted job IDs;
keep them even if a later step fails, and do not blindly rerun the block.

```bash
(
set -euo pipefail
cd "$HOME/kikuchipyCUDA/dictionary-indexing-cuda"
recovery_dir=$(mktemp -d "$HOME/kamiak-recovery-XXXXXXXX")
scontrol write batch_script 31985904 "$recovery_dir/merge-original.sh"
grep -q 'dictionary-run-31985902/indexed.h5' "$recovery_dir/merge-original.sh"
grep -q 'dictionary-run-31985903/indexed.h5' "$recovery_dir/merge-original.sh"
run="$HOME/kikuchipyCUDA/scans/di-debfd5dcc2dd"
replacement_phase=$(sbatch --parsable --mem=128G --gres=gpu:2 --time=03:00:00 \
  "$run/submit_two_gpu.slurm" \
  --patterns "$run/scan.up1" --ang "$run/scan.ang" \
  --master "$run/master1.sht" --devices 2 --limit 0 --resolution 1 --npa)
replacement_phase=${replacement_phase%%;*}
[[ "$replacement_phase" =~ ^[0-9]+$ ]]
printf 'Replacement phase job: %s\n' "$replacement_phase"
sed "s/dictionary-run-31985902\//dictionary-run-${replacement_phase}\//g" \
  "$recovery_dir/merge-original.sh" > "$recovery_dir/merge-replacement.sh"
bash -n "$recovery_dir/merge-replacement.sh"
replacement_merge=$(sbatch --parsable --partition=kamiak --cpus-per-task=2 \
  --mem=8G --time=00:30:00 --job-name=phase-merge \
  --dependency="afterok:${replacement_phase}:31985903" \
  "$recovery_dir/merge-replacement.sh")
replacement_merge=${replacement_merge%%;*}
[[ "$replacement_merge" =~ ^[0-9]+$ ]]
printf 'Replacement merge job: %s\n' "$replacement_merge"
scancel 31985904
printf 'Recovery scripts saved in %s\n' "$recovery_dir"
)
```

The original blocked merge is cancelled only after the new merge is accepted.
Both its dependency and its first input path have been replaced. The phase IDs,
master paths, and output directory remain from the original merge command.
This assumes `combined` has not already been created by another recovery attempt;
check that before running if anyone has already attempted recovery.

For app monitoring, save the current receipt and make a copy. In that copy's
`jobs` object, replace key `31985902` with the replacement phase ID and key
`31985904` with the replacement merge ID. Preserve each entry's `role`, the
`31985903` entry, and the rest of the receipt. Open the edited receipt in the app.
Restoring a receipt refreshes live state; old stored statuses are not trusted.
Never assign a new job ID to a different phase role.
