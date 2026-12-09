# Dissipative Coherence: source code

Source code for the paper

> Lamiral, O. L. *Dissipative Coherence: Regulatory Solvency and a Formal, Substrate-Independent Definition of Health for Active Dissipative Systems.* Preprint (version 2): https://doi.org/10.20944/preprints202611.0640.v2

| Folder | Contents |
|---|---|
| `paper-simulation/` | The worked example of the paper (Section 8): model, scenarios, runners, outputs and figure script. This is the code the paper cites, archived at Zenodo: https://doi.org/10.5281/zenodo.23745472 |
| `worked-examples/egbert-barandiaran-2011/` | The framework applied to the minimal metabolism of Egbert & Barandiaran (2011), with a cost of movement added. Written after the paper; it is not part of the Zenodo archive above. |

Each folder has its own README with what is taken from the source, what was chosen here, and how to run it. Requirements: Python 3, numpy, matplotlib.

## Versions

Each published version of the code has a git tag, and each published asset has its own DOI.

| Tag | What it corresponds to | DOI |
|---|---|---|
| `v1.0` | First release. `paper-simulation/` is identical, file for file, to the archive at https://doi.org/10.5281/zenodo.23745472 (paper v5.1). `worked-examples/egbert-barandiaran-2011/` is new in this release. | See the Zenodo record of this repository |

## AI use

The concepts are the author's. The formalisation and the code were developed with AI tools under his direction, as the paper states in its section on AI use.

## Licence

Creative Commons Attribution 4.0 International (CC BY 4.0), the same licence as the Zenodo archive of the paper's code. See `LICENSE`. You may reuse and adapt the code if you give credit: please cite the paper above.
