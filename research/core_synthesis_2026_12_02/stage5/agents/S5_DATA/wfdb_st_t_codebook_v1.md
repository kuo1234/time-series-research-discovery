# WFDB ST/T marker codebook (generic standard)

This is the generic WFDB annotation layer only. It does **not** assert how EDB
uses these markers or define an EDB episode until the authorized custody
vocabulary scan has been reviewed and frozen.

| WFDB symbol | `ecgcodes.h` code | Generic meaning | Generic aux behavior |
|---|---:|---|---|
| `s` | 18 (`STCH`) | ST change | No interval edge is implied by the generic code |
| `T` | 19 (`TCH`) | T-wave change | No interval edge is implied by the generic code |
| `"` | 22 (`NOTE`) | Comment annotation | `aux_note` is free-form text, not a standardized episode vocabulary |
| `+` | 28 (`RHYTHM`) | Rhythm change | `aux_note` may carry rhythm text; it does not itself define an ST/T episode |

The WFDB standard also defines other waveform and rhythm symbols. They are not
automatically treated as ST/T positives. Any such symbol carrying an ST/T-like
auxiliary value must be included in the frozen complete
`symbol × normalized-aux-style × channel` contract or cause
`LABEL_CONTRACT_BLOCKED`.

## Sources

- WFDB `ecgcodes.h`: <https://physionet.org/physiotools/wfdb/lib/ecgcodes.h>
- WFDB annotation format: <https://physionet.org/physiotools/wag/annot-5.htm>
- WFDB header format: <https://physionet.org/physiotools/wag/header-5.htm>

These are generic WFDB references, not EDB database documentation. The EDB
vocabulary scan has **not** been run: Owner rights confirmation is pending, and
E1-F permits EDB preparation only after the P5 development gate passes. Until
the scan and synthetic signature-coverage tests are complete, the operative
label-contract state is `LABEL_CONTRACT_BLOCKED`.
