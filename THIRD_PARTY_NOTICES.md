# Third-Party Notices

Wildfire AI Agent
Copyright (c) 2026 Mehmet Can Odabas

## 1. License Scope

The original application source code and documentation
are licensed under the MIT License.

Third-party datasets, pretrained models, dependencies,
and associated materials remain subject to their
respective licenses.

The MIT License does not replace or override these
third-party licenses.

## 2. CaBuAr Dataset

CaBuAr: California Burned Areas Dataset for Delineation

Authors:
- Daniele Rege Cambrin
- Luca Colomba
- Paolo Garza

License: CDLA-Permissive-2.0

Dataset:
https://huggingface.co/datasets/DarthReca/california_burned_areas

Repository:
https://github.com/DarthReca/CaBuAr

Publication:
IEEE Geoscience and Remote Sensing Magazine,
Vol. 11, No. 3, pp. 106-113, 2023.

DOI:
https://doi.org/10.1109/MGRS.2023.3292467

The demonstration data included in this project contain
selected and processed samples derived from CaBuAr,
including pre-fire and post-fire satellite imagery
and ground-truth burned-area masks.

The applicable data license is provided in LICENSE-DATA.

## 3. Satellite Imagery and Ground Truth

Credit is given to:

- European Union Copernicus Programme
- European Space Agency (ESA)
- Sentinel-2 mission
- California Department of Forestry and Fire
  Protection (CAL FIRE)

The original satellite observations and wildfire
perimeter information have been processed for
research and demonstration purposes.

## 4. TerraMind

TerraMind is a geospatial foundation model developed
by IBM, ESA Phi-lab, and the FAST-EO project.

License: Apache License 2.0

Copyright 2025 IBM Corporation.

Official repository:
https://github.com/IBM/terramind

Model collection:
https://huggingface.co/ibm-esa-geospatial

Apache License 2.0:
https://www.apache.org/licenses/LICENSE-2.0

This project uses cached geospatial embeddings
generated with TerraMind.

The original TerraMind foundation model weights
are not redistributed as part of this application.

## 5. Wildfire Segmentation Decoder

The wildfire segmentation decoder was developed
and trained as part of this project using
TerraMind-generated embeddings and CaBuAr
burned-area annotations.

The decoder architecture and associated project
implementation are original project components.

Third-party rights and applicable source licenses
remain unaffected.

## 6. Software Dependencies

This application uses third-party software libraries
and frameworks, including PyTorch, NumPy, Rasterio,
PyProj, FastAPI, Uvicorn, LangChain, LangGraph,
Matplotlib, Pillow, React, Vite, and Leaflet.

Each dependency remains subject to its own license.

## 7. Disclaimer

This application is an independent research and
portfolio demonstration.

It is not affiliated with or endorsed by IBM, ESA,
CAL FIRE, the CaBuAr authors, or other third-party
organizations mentioned in this document.

The generated wildfire assessments are intended
for informational and research purposes only.

They must not be used as a substitute for official
emergency response, evacuation, or operational
wildfire management information.