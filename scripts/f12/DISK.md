# Disk use of the f12 / ent checks without a GPU (read before running them, or a script built the same way, on a Mac)

- `scripts/f12/run.sh` builds a 32-expert stand-in checkpoint (`fake_small.py`) and converts it. The stand-in is sparse, about
  0.9 GB on disk. Its f12 directory is not sparse, about 13 GB: every layer's blocks carry row records every 3.5 to 7 MB, and APFS
  leaves no hole under about 32 MiB (measured 11-24: a file extended first and written every 16 MiB is fully allocated; every
  32 MiB stays sparse). So **the first run into an OUT writes about 14 GB; later runs must reuse that OUT**. OUT is fixed
  (argument 4, else `$F12_V1_OUT`, else `${TMPDIR:-/tmp}/stbl-f12-v1`). With the same stand-in (`F12_V1_FAKE`, recorded in
  `fake32.args`), a rerun keeps the f12 directory: the converter stops at its manifest, and the rest is small files written over.
  An f12 directory made from another stand-in is refused, not removed.
- `scripts/ent/run.sh` writes about 0.7 GB into an empty OUT and refuses an OUT that holds a previous run.
- Both scripts refuse to start with less than 10 GB free where OUT is; `run.sh` also needs 20 GB for a first run. Each prints how
  much its OUT takes at the end.
- For scripts of this kind (for example a resident-weights check built on `run.sh`):
  - Use one fixed output directory that a rerun writes over. Never make a new `try` / timestamped directory per run.
  - Check `df` before writing anything over 200 MB.
  - Make stand-ins sparse (truncate, then write only the filled parts). Copy large files with `cp -c` (APFS clone) or symlink them.
  - Do not delete a previous run's output automatically: fix the output directory and check the free space before writing.
