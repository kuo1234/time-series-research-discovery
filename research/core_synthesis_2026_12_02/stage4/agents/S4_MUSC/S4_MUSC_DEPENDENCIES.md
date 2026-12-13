# S4_MUSC runtime dependencies

- `e20_list.csv` is the frozen DEV-A candidate list (289 series / 222 groups).
- `lab.py`, `e8_pw_design.py`, `e3_whiten_mech.py`, and `e4_axis_debias.py` are the exact shared S4_MAIN helper snapshots used by the remote run. `e20_equal_count.py` is retained for the OEWK parity unit test.
- Runtime `lab.py` loads the shared S4 mini-lab assets from `$S4LAB_SP/assets/remote/` (renderer, `i96_core`, and TSB-AD metric implementation) and DEV-A data from `$S4LAB_SP/data/tsbadu/TSB-AD-U`. Their hashes and installed package versions are written to each `musc_metadata_<tag>.json`.
- The experiment runner itself only reads the existing layer-12 cache selected by the exact renderer-image SHA-256. It does not call the encoder.
