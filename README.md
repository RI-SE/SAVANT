![SAVANT logo](./docs/savant_logo.png)

# SAVANT - Semi-automated video annotation toolkit

[![Markit CI](https://github.com/RI-SE/SAVANT/actions/workflows/markit_ci.yml/badge.svg)](https://github.com/RI-SE/SAVANT/actions/workflows/markit_ci.yml)
[![Edit CI](https://github.com/RI-SE/SAVANT/actions/workflows/edit_ci.yml/badge.svg)](https://github.com/RI-SE/SAVANT/actions/workflows/edit_ci.yml)
[![Trainit CI](https://github.com/RI-SE/SAVANT/actions/workflows/trainit_ci.yml/badge.svg)](https://github.com/RI-SE/SAVANT/actions/workflows/trainit_ci.yml)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

A toolkit for 2D-annotation of video with rotated bounding boxes and object tagging.
- *markit* - automated annotation (supports YOLO for object detection and classification, optical flow for motion detection, ArUco detection for geotags, and VLM-based scene analysis for scenario tagging)
- *edit* - manual annotation or corrections of pre-annotated video, and annotation quality assurance
- *trainit* - managing datasets and training object detection models

The initial use-case is aerial video annotation of traffic, supported by the use of ASAM OpenLabel output and a traffic-focused default ontology.

> [!NOTE]
> This open source project is maintained by [RISE Research Institutes of Sweden](https://ri.se/). See [LICENSE](LICENSE) file for open source license information.


## Installation

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone git@github.com:RI-SE/SAVANT.git
cd SAVANT
uv sync --extra all-apps
```

## Repository Structure

| Directory | Description |
|-----------|-------------|
| [markit/](markit/) | Automated video annotation ([README](markit/README.md)) |
| [edit/](edit/) | Desktop application for manual label editing and quality assurance ([README](edit/README.md)) |
| [trainit/](trainit/) | YOLO training and dataset tools ([README](trainit/README.md)) |
| [savant_common/](savant_common/) | Shared library for OpenLabel I/O and ontology parsing ([README](savant_common/README.md)) |
| [utils/](utils/) | CLI utilities ([README](utils/README.md)) |
| [ontology/](ontology/) | SAVANT ontology definition ([README](ontology/README.md)) |
| [schema/](schema/) | Supported ASAM OpenLabel subset JSON schema ([README](schema/README.md)) |

## Example Workflow

1. **Capture** - Record aerial video of traffic scenario
2. **Auto-annotate** - Run `markit` to detect and track objects
3. **Review** - Use `edit` to correct annotations and verify quality
4. **Train** - Use `trainit` to fine-tune models with corrected data
5. **Iterate** - Re-run markit with improved model

https://github.com/user-attachments/assets/31449e6b-2ca5-4602-a8c7-656f9c43bd97

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for release history (reconstructed from git history; not curated at release time).

## License

SAVANT is licensed under the [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE).

### Dependencies and Their Licenses

All runtime dependencies use permissive or compatible copyleft licenses. AGPL-3.0 is compatible with GPL-3.0, LGPL, Apache 2.0, MIT, BSD, and PSF licenses when used as dependencies. Apache 2.0 is one-directionally compatible: Apache 2.0 code may be included in an AGPL-3.0 project, but not vice versa.

**Runtime (all components):**
- **PyQt6** – GPL v3 (commercial license available from Qt Group)
- **PyQt6-Qt6** – LGPL v3 (Qt framework; bundled with PyQt6)
- **opencv-contrib-python** – Apache 2.0
- **NumPy** – BSD 3-Clause
- **pydantic** – MIT
- **PyYAML** – MIT
- **rdflib** – BSD 3-Clause
- **appdirs** – MIT
- **matplotlib** – PSF-based (BSD-compatible; see [matplotlib license](https://matplotlib.org/stable/project/license.html))
- **httpx** – BSD 3-Clause

**Runtime (markit component only):**
- **ultralytics** – AGPL-3.0
- **lap** – BSD 2-Clause
- **dataprov** – MIT

**Development (optional):**
- **pytest** – MIT
- **pytest-cov** – MIT
- **pytest-mock** – MIT
- **flake8** – MIT
- **black** – MIT

> ⚠️ **Note on `ultralytics`:** The YOLOv8/YOLO11 library is itself AGPL-3.0 licensed. Using it in a commercial or proprietary product requires a separate commercial license from Ultralytics. SAVANT's AGPL-3.0 license is consistent with this requirement.

## Acknowledgement
<br><div align="center">
  <img src="docs/synergies.svg" alt="Synergies logo" width="200"/>
</div>

This package is developed as part of the [SYNERGIES](https://synergies-ccam.eu/) project.

<br><div align="center">
  <img src="docs/funded_by_eu.svg" alt="Funded by EU" width="200"/>
</div>

Funded by the European Union. Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union or European Climate, Infrastructure and Environment Executive Agency (CINEA). Neither the European Union nor the granting authority can be held responsible for them.
