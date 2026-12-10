# Vendored third-party code

`olives.py` in this directory is third-party work, kept verbatim. It is not
part of the package's own code: it is excluded from ruff, carries no docstring
or size rules, and the package does not modify it.

- **Upstream name and version:** `OLIVES_v2.0.1_M3.0.0.py` (OLIVES v2.0.1, model M3.0.0)
- **Author:** Kasper Busk Pedersen
- **Date:** 29 July 2024
- **Citation:** Pedersen et al., J. Chem. Theory Comput. (2024),
  DOI: [10.1021/acs.jctc.4c00553](https://doi.org/10.1021/acs.jctc.4c00553)
- **Status:** unmodified. It currently has no caller and no entry point, so it
  cannot be run through `md-sim`.

Its dependency `networkx` is declared in the `prep` extra for this file alone.
