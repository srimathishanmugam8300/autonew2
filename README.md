# AI-Assisted Data Labeling Pipeline

## Overview
This project automates image data labeling using a combination of Embedding Models, Unsupervised Clustering, Geometric Boundary Detection, and LLM Reasoning.

## Project Structure
- `data/`: Contains raw, intermediate, and final datasets.
- `configs/`: YAML configuration files.
- `prompts/`: LLM prompt templates.
- `src/`: Core python modules for each pipeline step.
- `notebooks/`: Jupyter notebooks for experimentation.

## Workflow
1. **Ingestion**: Load seed and unlabeled images.
2. **Embeddings**: Convert images to vectors.
3. **Clustering**: Group similar images.
4. **Boundary Detection**: Find edge cases in clusters.
5. **LLM Labeling**: Label clusters and edge cases.
6. **Learning**: Derive simple rules from LLM labels.

## Usage
```bash
python main.py --mode run_all
```
