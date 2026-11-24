#!/bin/bash
# Downloads the LLMRouterBench results bundle (about 1.3 GB) and extracts only LiveCodeBench.
# Source: https://huggingface.co/datasets/NPULH/LLMRouterBench (MIT license)
set -e
mkdir -p data/raw
cd data/raw
if [ ! -f bench-release.tar.gz ]; then
    curl -L -o bench-release.tar.gz https://huggingface.co/datasets/NPULH/LLMRouterBench/resolve/main/bench-release.tar.gz
fi
tar xzf bench-release.tar.gz bench-release/livecodebench
echo "done, files are in data/raw/bench-release/livecodebench"
