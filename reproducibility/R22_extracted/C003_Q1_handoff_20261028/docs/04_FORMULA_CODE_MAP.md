# C003 formula-to-code map

| Scientific object | Implementation |
|---|---|
| Periodic Laplacian | `periodic_laplacian` in `remote/run_c003_colab.py` |
| Conservative compact kernel and second moment | `compact_nonlocal_operator` |
| Constant/variable order profiles | `alpha_profile` |
| L1 history term | `l1_history` |
| Heterogeneous normalized birth/transmission fields | `normalized_bump`, `simulate` |
| Semi-implicit positive update | `simulate` |
| Independent integer-order check | `independent_integer_ode_check` |
| 2x2 factorial interaction and convergence | `factorial_analysis` |
| Figure data and vector/raster figures | `make_figures` |
| Integrity and result ZIP | `sha256`, `main` |

The self-contained runner is the executed source of truth. Historical C001 temporal files are lineage/supporting evidence only.
