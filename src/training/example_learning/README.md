# Example-Based Learning

## Task Overview

This module implements **few-shot learning** for predicting stroke parameters from images based on example demonstrations.

### Problem Formulation

**Input:**
- `n-1` example pairs: `[(image₁, stroke_params₁), (image₂, stroke_params₂), ..., (imageₙ₋₁, stroke_paramsₙ₋₁)]`
- 1 query image: `imageₙ`

**Output:**
- Predicted stroke parameters: `stroke_paramsₙ`

**Key Properties:**
- Examples are **unordered** (permutation invariant)
- Task is **one-shot prediction** (predict all stroke parameters at once)
- Examples demonstrate the relationship between images and their underlying stroke parameters
