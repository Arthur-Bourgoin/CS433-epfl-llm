#!/bin/bash
# Source from the repository root on this cluster.
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/nfs/alili/cs433-nanochat}"
export CLUSTER_CA_BUNDLE="${CLUSTER_CA_BUNDLE:-/home/alili/test.crt}"
export SSL_CERT_FILE="$CLUSTER_CA_BUNDLE"
export REQUESTS_CA_BUNDLE="$CLUSTER_CA_BUNDLE"
export CURL_CA_BUNDLE="$CLUSTER_CA_BUNDLE"
export PYTHONPATH="$PWD/runs/cluster_python:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export EXPERIMENT_SOURCE_SNAPSHOT="${EXPERIMENT_SOURCE_SNAPSHOT:-/nfs/alili/cs433-rayane-baselines-source.tar.gz}"
