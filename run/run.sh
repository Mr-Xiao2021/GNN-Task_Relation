#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

python run/cora_node_train.py
python run/cora_link_train.py
python run/pubmed_node_train.py
python run/pubmed_link_train.py
python run/arxiv_train.py
python run/wn18rr_train.py
