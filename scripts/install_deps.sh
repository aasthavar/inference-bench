#!/bin/bash

# conda activate bench

pip install --upgrade pip
pip install uv

uv pip install hydra-core
uv pip install pandas

# install sglang with all extras
uv pip install "sglang[all]>=0.5.3rc0"

# install vllm
uv pip install vllm==0.10.2

echo "Dependencies installed!"