@echo off
rem Start InferDeck with the Python on PATH; arguments are passed through (e.g. inferdeck --demo).
python -X utf8 "%~dp0inferdeck.py" %*
