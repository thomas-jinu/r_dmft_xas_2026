# Building Cincuenta

Build configuration has not yet been specialized for this workflow. The solver
checkout is external, at
`/Users/qqt/Library/CloudStorage/Dropbox/ORNL/Codes/dmrgpp_cincuenta`.
Consult its `cincuenta/README.md` and top-level DMRG++ build instructions.
The checkout was moved from `r_dmft_xas/code/dmrgpp`; CMake caches may retain old
absolute paths and should be reconfigured before rebuilding.
`scripts/cincuenta_config.py` controls executable paths (`DMRGPP_ROOT` can override
the local checkout location).

Before adding a project-specific build script, confirm the target system, compiler/MPI stack, math libraries, and desired executable location. Do not build or overwrite the shared `dmrgpp` tree from this workflow without an explicit build configuration.
