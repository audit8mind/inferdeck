@echo off
rem Start InferDeck with the Python on PATH; arguments are passed through (e.g. inferdeck --demo).
rem The window title names InferDeck instead of the shortcut and the command line.
title InferDeck
python -X utf8 "%~dp0inferdeck.py" %*
