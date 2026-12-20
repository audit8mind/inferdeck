@echo off
title InferDeck - passive hybrid
python -B -X utf8 "%~dp0inferdeck.py" --hybrid-only --collect 6 %*
