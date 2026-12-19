---
title: AI Data Analyst Agent
GIVE A TRY:https://huggingface.co/spaces/Klaus22/AI_data_analyst
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
suggested_hardware: zero-a10g
pinned: false
---

# AI Data Analyst Agent

A Gradio-based AI data analyst adapted from the original Google Colab notebook.

## Features

- CSV and Excel upload with automatic CSV delimiter detection
- Dataset preview, column types, data quality, missing values and outliers
- Qwen 2.5 1.5B Instruct-powered agent planning and report generation
- AutoML classification and regression with three candidate models
- Model explainability using permutation importance
- Agent session memory
  
##GIVE A TRY
https://huggingface.co/spaces/Klaus22/AI_data_analyst
## Hardware

This Space is configured for Hugging Face ZeroGPU. ZeroGPU access for hosting requires an eligible Hugging Face account. Free personal accounts must be in good standing, have a verified email address, and be at least 30 days old. Free accounts can host up to two ZeroGPU Spaces.

If your account is not eligible, you may need to request a community GPU grant or use another hosting option. CPU Basic Gradio Spaces are not currently a free fallback for accounts without the required subscription.

## Notes

- The first launch downloads the Qwen model and may take several minutes.
- ZeroGPU inference is subject to daily visitor quotas and queue availability.
- Free Spaces can sleep after inactivity.
- This is a prototype. Uploaded datasets and agent memory are held in process memory and are not durable storage.
