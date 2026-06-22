# Evaluation Report

## Model

Gemini 2.5 Flash (Vision)

## Final Strategy

A single-call multimodal review pipeline was used. Each claim is processed using one Gemini API request containing:

* User claim conversation
* Submitted image set
* Object type (car, laptop, package)
* Allowed output schema

The model returns structured JSON containing evidence assessment, issue classification, object part identification, claim status, risk indicators, and severity.

A lightweight rule-based layer performs:

* Output normalization
* User history risk augmentation
* Schema validation
* CSV generation

## Sample Evaluation

The solution was validated against labeled examples in `dataset/sample_claims.csv`.

Observed strengths:

* Accurate object-part detection
* Good claim support/contradiction decisions
* Strong image-grounded reasoning
* Effective identification of image quality risks

Observed weaknesses:

* Severity occasionally overestimated
* Multi-image consistency errors in some cases
* Certain glass-related damages classified more severely than expected

## Operational Analysis

### Model Calls

* Approximately 1 Gemini API call per claim
* 44 test claims processed
* No repeated calls for cached claims

### Token Usage

Approximate per claim:

* Input text: 500–1000 tokens
* Output JSON: 150–400 tokens

### Image Usage

* 1–3 images per claim
* Images loaded locally using PIL
* Images sent directly as multimodal inputs

### Cost Estimate

The project was developed using Gemini 2.5 Flash free-tier access.

Estimated production usage:

* 44 model calls
* Low overall inference cost
* Vision processing dominates total cost

### Runtime

Observed runtime:

* ~1–3 seconds per claim
* Additional delay introduced when free-tier rate limits were encountered

### TPM/RPM Considerations

The solution uses:

* Local JSON caching (`code/cache/`)
* Resume-safe processing
* Sequential execution

Caching prevents completed claims from being reprocessed after interruptions or quota exhaustion.

## Final Output

The final system generated predictions for all claims in `dataset/claims.csv` and produced a valid `output.csv` matching the required schema.
