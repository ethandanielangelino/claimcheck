#!/bin/sh
# Zip the committed code for upload to Colab or Kaggle. Only tracked files go in, so no secrets.
set -eu
cd "$(dirname "$0")/.."
git archive --format=zip -o store/claimcheck-colab.zip HEAD -- \
  README.md pyproject.toml config src tests notebooks
echo "Made store/claimcheck-colab.zip"
