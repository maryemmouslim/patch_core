#!/usr/bin/env bash
# Refait toutes les expériences dans l'ordre (voir REPRODUIRE.md). Durée totale : environ 35 h sur CPU.
set -e
export PYTHONIOENCODING=utf-8
python -m pytest -q tests
python -m etape2.run
python -m etape3.run
python -m etape4.run
python -m etape5.run
for c in principal cout courbe_n graines ablations; do python -m etape6.run $c; done
python -m etape6.analyse
for c in geometrique derive rd; do python -m etape7.run $c; done
python -m etape7.analyse
