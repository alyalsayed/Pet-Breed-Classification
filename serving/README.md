# Serving & Deployment Assets

This directory is reserved for deployment and runtime configuration assets:
- BentoML service packaging (`service.py`, `bentofile.yaml`)
- Triton inference server model repository configs
- Docker Compose and container runtime manifests
- Nginx canary traffic-splitting configs

The core application API code lives under [`src/pet_breed_classification/api/`](../src/pet_breed_classification/api/).
