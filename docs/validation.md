# Local extraction validation — 19 December 2026

The standalone AI package passed its source suite and all six required real
native integration tests against the clean simulator cutover
`561bb62ebe63ba2badf4dbafeacce57a0f472251`.
The installed native wheel contains the five remaining native-owned Python
modules and all 1,262 packaged data files. The AI code and tests used here
match the source hashes recorded in the receipt.

## Observed feedback times

| Operation | Wall time | Result |
| --- | ---: | --- |
| Verify and install the existing native wheel | 5.785 s | Passed; no native build |
| Build the pure Python AI wheel | 1.834 s | Passed |
| Install the AI wheel | 1.082 s | Passed |
| Full source unit command | 27.250 s | 140 tests and 131 subtests passed |
| Installed native command, including corpus and runtime setup | 178.319 s | All six tests passed; zero skips |

These are one-run measurements on the validation host, with Python dependencies
already installed. Other catalog-boundary C++ compilation was active elsewhere
on the host during the final native gate. These are not cold-machine CI
estimates or a controlled comparison with the earlier layout. The pytest runner reported 25.89 seconds;
the six native tests themselves took 128.069 seconds. Native compilation is
absent from every AI command in this table.

The source suite deliberately deselected the six native cases and verified
that it never loaded `tft_simulator._native`. Its canonical trajectory code
came from the verified engine wheel. The separate native command used the
actual installed extension and AI wheel from an unrelated temporary directory,
with Python isolation enabled. Its executable path contained only the virtual
environment, so the required toolchain check found no CMake or C/C++ compiler.
This local check does not claim the validation host has no installed compiler.
The declared runtime CI container separately omits compiler packages.

## Native behavior exercised

The required cases cover supplied Set 19 board reset, layout and fixed-opponent
replay, one-combat episode horizons, greedy/beam candidate comparison, held-out
search evaluation, and the Set 19 evaluation command. Provisional numeric data
was rejected without explicit consent before the admitted smoke.

The training integration used two spawned workers, two training cases, eight
preparation combats, two demonstration combats, two on-policy combats, and
three actual PPO optimizer steps. The original corpus coverage and
train/validation/test separation guards remained enabled. This verifies the
extracted execution path; it makes no claim about learned strategy quality or
live-game fidelity.

## Evidence and identity

- [Installed native receipt](validation/native-561bb62e.json) records the native
  source, extension and data hashes, AI wheel digest, installed module and lock
  hashes, exact test/script hashes, package paths, Torch version and no-skip result.
- [Structured results](validation/summary-561bb62e.json) record command timings,
  counts, training execution, and qualification boundaries.
- [Source unit output](validation/unit-561bb62e.txt) records the complete pytest
  summary and slowest tests.
- [Simulator CMake metadata receipt](validation/cutover-metadata-561bb62e.json)
  records the isolated test registration check.

The simulator metadata check configured `BUILD_TESTING=ON`, full-game, RL and
Python on, and legacy Set 18 off. It registered 465 tests, found no missing
Python test files, retained the Set 19 and trajectory labels, and found the
removed AI test registrations absent. It compiled no native targets and does
not stand in for a full native CTest run.

The AI wheel tested here is `tft_ai-0.1.0.dev1-py3-none-any.whl`, SHA-256
`a5e17b1026a498a1d780481ce5fe3a5bad82445c83b4159745646ec66a3fb726`.
All sixteen installed AI modules, the engine lock, and the four recorded
native test/script inputs were compared byte-for-byte by hash with this
checkout after the run.

This is local development-candidate validation. The private release download
and hosted GitHub Actions workflow had not executed when this record was
created. Their later outcomes must be reported separately; mirroring the
artifact does not grant successful-staging-CI qualification.
