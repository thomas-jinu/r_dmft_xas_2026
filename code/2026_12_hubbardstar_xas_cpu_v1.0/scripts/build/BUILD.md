# NERSC CPU build

The executable build script is **`nersc_build_cpu.sh`**, adapted from the
`r_rtcvsttc` CPU v3.2 workflow. Run it on NERSC from the external DMRG++/Cincuenta
Git checkout, not from the research workflow repository:

```bash
cd /path/to/dmrgpp_cincuenta
bash /path/to/r_dmft_xas/code/2026_12_hubbardstar_xas_cpu_v1.0/scripts/build/nersc_build_cpu.sh
```

It uses the same module stack as the CPU batch workflows:

- `PrgEnv-gnu/8.7.0`
- `cray-mpich/9.1.0`
- `cray-libsci/26.03.0`
- `cray-hdf5/1.14.3.7`

The configuration enables `DMRGPP_USE_MPI=ON` and Kokkos Threads, disables
Kokkos CUDA/HIP/OpenMP backends, uses LibSci BLAS/LAPACK, and builds with Ninja.
Both **Cincuenta and DMRG++** are installed and checked for executable presence.
The script does not run calculations, run CTest or submit jobs.

Default paths inside the checkout:

```text
build_perlmutter_cpu_threads_cincuenta/
installdir_cpu_cincuenta/bin/cincuenta
installdir_cpu_cincuenta/bin/dmrg
```

A build directory containing a CMake cache is refused; no existing build is
removed. Override `BUILD_DIR` to use another fresh build. Override `INSTALL_DIR`
if needed; CMake installation can replace files in that selected installation
prefix, so choose an unused prefix when preserving existing binaries.

Other overrides inherited from RTC/TTC: `BUILD_JOBS`, `BASE`, `BOOST_ROOT`,
`GSL_ROOT_DIR`, `CMAKE_PREFIX`, `HDF5_ROOT` and `LIBSCI_DIR`. CMake, Ninja, Boost,
GSL and suitable CPU-only Kokkos dependencies must be available. Check that
`Kokkos_DIR`, `KokkosKernels_DIR` and `CMAKE_PREFIX_PATH` do not select GPU builds.
Moving a checkout can leave stale absolute paths in CMake caches: use a fresh
build, not the moved macOS build directory.

After installation, set the workflow's executable paths:

```bash
export NERSC_CINCUENTA_EXE=/path/to/dmrgpp_cincuenta/installdir_cpu_cincuenta/bin/cincuenta
export NERSC_DMRG_EXE=/path/to/dmrgpp_cincuenta/installdir_cpu_cincuenta/bin/dmrg
```

These are read by `scripts/cincuenta_config.py`. Keep build modules and
`scripts/common/nersc_workflow.py` module loads synchronized. An MPI library in
`ldd` output alone does not certify that Cincuenta uses MPI; the script also checks
`DMRGPP_USE_MPI=ON` in the configured CMake cache. Before production, test one-rank
and multi-rank calculations on NERSC.

**Validation:** shell syntax is checked locally. Compilation, dependency versions,
MPI runtime and numerical behavior have not been validated on NERSC here.
