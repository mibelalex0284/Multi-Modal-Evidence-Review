# Multi-Modal Evidence Review System

## Overview

This project verifies insurance-style damage claims for cars, laptops, and packages using images, claim conversations, user history, and evidence requirements.

The system uses Gemini 2.5 Flash Vision to analyze submitted images and determine whether the claim is supported, contradicted, or lacks sufficient evidence.

## Approach

1. Load claim records from CSV files.
2. Load all submitted images for a claim.
3. Send claim text and images to Gemini Vision in a single multimodal request.
4. Receive structured JSON output.
5. Apply normalization and validation rules.
6. Merge user-history risk signals.
7. Generate output.csv in the required schema.

## Features

* Multimodal image + text analysis
* User history risk integration
* Evidence sufficiency assessment
* Damage classification
* Local JSON caching for resume-safe execution
* Automatic CSV generation

## Setup

### Install dependencies

```bash
pip install pandas pillow python-dotenv google-generativeai
```

### Configure API Key

Create a `.env` file:

```env
GEMINI_API_KEY=YOUR_API_KEY
```

### Run

```bash
python main.py
```

Predictions will be written to `output.csv`.

## Evaluation

Evaluation artifacts are located in:

```text
evaluation/
```

including the evaluation report and evaluation scripts.

## Model

Gemini 2.5 Flash Vision

## Output

The system generates predictions matching the schema specified in the problem statement.
