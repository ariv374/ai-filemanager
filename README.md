# ai-filemanager

Loam helps me understand and take control of my digital life, and shows me the progress I've made.

The full product definition, with its revision history, is in [docs/PRODUCT_DEFINITION.md](docs/PRODUCT_DEFINITION.md).

## What this repository contains today

`data_pipeline.py` extracts metadata from PDF, audio, and image files, writes it to JSON sidecar files, and indexes it for semantic search. File handling is one part of Loam, not its definition. The product definition does not expand what is implemented here.
