@echo off
:: One-time push helper -- prompts for your GitHub token at a hidden prompt and pushes once.
:: Create an EMPTY repo on github.com first, then run this.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0push.ps1"
