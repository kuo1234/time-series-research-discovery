The original generator smoke attempt failed its endpoint check before model scoring. Inspection caught a symmetric half-cycle, a reversed regime taper and absence of legal normal test transients. Corrected generation uses one antisymmetric full cycle with common exact endpoints, tapers the offset out of the center, and retains legal and anomalous balanced-sign pairs. Persist phase/offset coverage, including gaps. This is an engineering correction before measurement.

Native saved-score reproduction on exposed A3 TS2 passed for all four original arms (see legacy_gate.json). Pixel intervention hashes and measured B0/B3 drift are in pixel_gate_root.json. Historical vectors remain untouched.

The geometry checks measure the entire changed column stripe including antialiased boundaries. Relative feature drift measures context sensitivity under this particular counterexample, not a bound for other signals.
