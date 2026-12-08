# NADiSSP-Corpus v0.1.0 — initial citable research software release

**Release status:** prepared for legal/IP review; not yet published as a GitHub Release.

**Proposed tag:** `v0.1.0`  
**Proposed release date:** 8 December 2026  
**Proposed licence:** Apache-2.0, subject to confirmation that the repository contributors and any relevant institutional rights-holders authorize this licensing.

## Thesis title and research aim

**DEVELOPMENT OF A TRANSFER LEARNING AND DOMAIN ADAPTATION FRAMEWORK FOR PREDICTIVE MAINTENANCE IN NIGERIA’S HETEROGENEOUS OIL AND GAS ASSETS**

The aim of the study is to develop a transfer learning and domain adaptation framework for predictive maintenance in Nigeria’s heterogeneous oil and gas assets.

The repository and its evidence are organized around the study's four specific objectives:

1. **Domain-shift quantification:** quantify domain shifts in multivariate sensor data across heterogeneous Nigerian oil and gas assets.
2. **Framework development:** design a transfer learning and domain adaptation framework for predictive maintenance in heterogeneous industrial environments.
3. **Performance evaluation:** evaluate the predictive, adaptation, computational and economic performance of the proposed framework using appropriate performance metrics.
4. **Robustness and generalisability:** validate the robustness and generalisability of the proposed framework under operational conditions representative of Nigeria's oil and gas sector.

These objectives are the governing research frame for project descriptions, evidence mapping and release documentation. The evidence must still be described at the scale and within the limitations actually achieved; an objective's inclusion does not imply that every intended validation activity is complete.

## Software overview

NADiSSP-Corpus (NADiP: Nigerian-Adapted Domain-Invariant Prognostics) is the research codebase and reproducible evidence repository supporting the study. It includes corpus-preparation and modelling code, experiment configurations, automated tests, analysis scripts, evidence manifests, research protocols and thesis-facing documentation for predictive maintenance and remaining useful life (RUL) research across heterogeneous industrial assets.

## Scope and scientific boundaries

This release records the repository state at the proposed v0.1.0 baseline. Its evidence must be interpreted within the limitations documented in the README and linked close-out reports:

- The corrected-v7 and corrected-v7c full-scale confirmatory programmes (140 runs each) are not complete.
- Objective 2's 140-run evaluation is a reduced-scale evaluation, not the corrected-v7/v7c full-scale programme.
- Nigerian target conditions in the temporal pipeline are simulated from benchmark data; Nigerian operator telemetry and independent Nigerian field validation have not been obtained.
- Objective 4 conclusions are limited to the documented benchmark/simulation and host-computing scope; intended edge-device and production validation remain outstanding.
- Dataset-specific tasks remain distinct: 3W, AI4I 2020 and ESPset are not assigned RUL targets where valid RUL labels are absent; ESPset is treated as a frequency-domain task.
- Economic outputs are scenario-model results under stated assumptions, not measured operator savings or guaranteed commercial returns.
- The full validation ambition in Objective 4 remains distinct from the completed benchmark/simulation work; no Nigerian field generalisability claim is made.

The repository README and evidence reports are authoritative for methods, provenance, numerical results and limitations.

## Citation

Use the repository's `CITATION.cff` metadata and GitHub's **Cite this repository** function. Once the GitHub release is published and archived, cite the version-specific DOI if a Zenodo archive is connected and minted.

**Provisional software citation (before DOI):**

Thompson, E. (2026). *NADiSSP-Corpus (NADiP): Transfer Learning and Domain Adaptation for Predictive Maintenance in Nigerian Oil and Gas Assets* (v0.1.0). GitHub. https://github.com/EkeminiThompson/NADiSSP-Corpus

## Included in this proposed baseline

- Research code, configurations, scripts and tests tracked in Git at the release commit.
- Citation metadata and the project overview.
- Research methods, audits, evidence manifests and scope limitations tracked in Git.

## Not included or not granted by this software release

- Raw third-party datasets, unless separately supplied under their own terms.
- University-owned or third-party intellectual property not authorized for redistribution.
- A warranty of fitness, operational safety, production readiness or field generalizability.
- Any claim that benchmark-derived simulation is Nigerian operator data.

## Pre-publication checklist

- [ ] Confirm ownership/licensing authority for the software with the UNIZIK Bureau of Intellectual Property (BIP), including the effect of University resources, funded time, facilities, research-programme participation and any signed postgraduate IP agreement.
- [ ] Confirm that all contributors have authority to license their contributions and that no employer, sponsor, collaborator or third-party agreement restricts release.
- [ ] Audit source files, copied snippets, bundled assets and dependencies for third-party licence and attribution requirements.
- [ ] Confirm that no raw data, confidential information, credentials, personal data or restricted checkpoints are included in the release archive.
- [ ] Merge the Apache-2.0 licence only after the licensing authority is confirmed.
- [ ] Publish the GitHub release and create a versioned Zenodo archive/DOI; then update the citation metadata and README with the DOI.
