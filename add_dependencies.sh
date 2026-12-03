#!/usr/bin/env bash

## Code to install packages under dependencies and correct dependency-groups

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd -- "$SCRIPT_DIR"

uv add pydantic pydantic-settings httpx \
       langchain langchain-ollama langchain-openai langchain-chroma \
       langchain-text-splitters langchain-mcp-adapters mcp chromadb

uv add --dev pytest deepeval ruff mypy
