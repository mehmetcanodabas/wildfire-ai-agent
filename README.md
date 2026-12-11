# wildfire-ai-agent

Geospatial Foundation Model and Agentic AI for Wildfires

**Live Application:** [Wildfire AI Agent – Hugging Face Spaces](https://huggingface.co/spaces/mehmetcanodabas/wildfire-ai-agent)

This project implements an end-to-end geospatial AI application for satellite-based wildfire burned-area detection and interactive analysis using the TerraMind foundation model, a custom CNN segmentation decoder, and a LangGraph-based AI agent.

Pre-fire and post-fire Sentinel-2 multispectral satellite imagery from the CaBuAr dataset were processed using a pretrained, frozen TerraMind foundation model. The extracted geospatial embeddings were combined through channel-wise concatenation and used to train a lightweight CNN decoder for pixel-level burned-area segmentation.

The trained model was evaluated on five spatially separated held-out test regions and compared against the conventional differenced Normalized Burn Ratio (dNBR) method. Spatial grouping and geographic footprint verification were implemented to prevent spatial data leakage between training, validation, and test datasets.

The segmentation model was integrated into an interactive web application featuring an LLM-powered agent capable of executing geospatial analysis tools, comparing wildfire regions, evaluating detection accuracy, analyzing vegetation changes, and controlling map visualization through natural-language requests.

![Wildfire AI Agent Application](docs/application_demo.png)

### Key Results

- Developed an **end-to-end geospatial AI application combining a foundation model and Agentic AI**.
- Processed **153 Sentinel-2 image pairs** across 37 spatial groups, including 142 training, 6 validation, and 5 test samples.
- Implemented **spatial leakage prevention** using geographic footprints, spatial grouping, and Union-Find.
- Extracted and cached **TerraMind geospatial embeddings** from 12-band satellite imagery at 20 m spatial resolution.
- Developed and trained a **lightweight CNN segmentation decoder** entirely on CPU.
- Achieved **91.17% global F1-score** and **83.77% global IoU** on the validation dataset.
- Achieved **92.46% global F1-score**, **85.98% global IoU**, and **98.36% precision** on five held-out test regions.
- Improved global test F1-score by **20.60 percentage points** compared with the conventional dNBR method.
- Reduced burned-area estimation MAE by approximately **70.09%** compared with dNBR.
- Implemented a **LangGraph-based AI agent with 14 tools**, conversation memory, scope validation, and application context awareness.
- Developed an interactive geospatial application with **5 wildfire regions and 12 visualization layers**.
- Containerized the application using **Docker** and deployed a publicly accessible demo on **Hugging Face Spaces**.

### Wildfire Segmentation Workflow

Sentinel-2 Imagery → TerraMind Feature Extraction → Embedding Concatenation → CNN Decoder → Burned-Area Segmentation

![Wildfire Segmentation Workflow](docs/wildfire_segmentation_workflow.png)

### Agentic AI Workflow

User Query → Context & Scope Validation → LLM Agent → Iterative Tool Execution → Analysis Results → Interactive Response

![Agentic AI Workflow](docs/agentic_ai_workflow.png)

### Result Snapshots

[Global Performance Comparison](results/decoder_evaluation/global_performance_comparison.png): Comparison of global F1-score and IoU between TerraMind-based segmentation and dNBR.

[Individual Test Performance](results/decoder_evaluation/individual_test_comparison.png): F1-score and recall comparison across five held-out wildfire regions.

[Burned Area Estimation](results/decoder_evaluation/burned_area_comparison.png): Comparison of AI-predicted, dNBR-estimated, and reference burned areas in hectares.

[Segmentation and Error Maps](results/decoder_evaluation/test_sample_04.png): Pre-fire and post-fire imagery, ground truth, AI segmentation, dNBR segmentation, and pixel-level error maps.

### Data Sources and Foundation Model

- **Dataset:** [CaBuAr – California Burned Areas Dataset](https://huggingface.co/datasets/DarthReca/california_burned_areas)
- **Satellite Imagery:** Sentinel-2, Copernicus Programme
- **Foundation Model:** [TerraMind](https://github.com/IBM/terramind)
- **Geographic Information:** [U.S. Census Bureau Geocoder](https://geocoding.geo.census.gov/)

### License

The project source code is released under the [MIT License](LICENSE). Dataset licensing and third-party acknowledgements are provided in [LICENSE-DATA](LICENSE-DATA) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

This application is intended for research and demonstration purposes, not operational wildfire monitoring or emergency decision-making.

**Keywords:** Python, Agentic AI, Burned Area Mapping, Deep Learning, Docker, Earth Observation, FastAPI, Geospatial AI, Geospatial Foundation Models, Hugging Face Spaces, LangChain, LangGraph, Leaflet, LLM, Machine Learning, PyTorch, React, Remote Sensing, Semantic Segmentation, Sentinel-2, Spatial Data Leakage Prevention, TerraMind, Tool Calling, Vision Transformers, Wildfire Detection.
