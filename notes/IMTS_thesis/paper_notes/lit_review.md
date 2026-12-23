# Literature Review

## Chronos-1

### Abstract 
- Univariate time series forecasting.
- Adaptation of LLM to time series through adaptation (Tokenization + Scaling + Bin Quantization).

### 3.1 Time Series Tokenizaiton
1. Mean Scaling:  $\hat{x_{i}} = (x_i - m) / s$
   - Preservation of 0 values (semantically contains meaning e.g. zero sale, zero energy...)
   - $m = 0$ and $s = \frac{1}{N} \sum |x_i|$
   - So no scaling to preserve 0 values + absolute values so the mean doesn't cancel out
2. Quantization: $B$ bins ; $q : \R \rArr \{1,2,...\}$
   - Add `PAD` and `EOS` following generic LLM structure for adaptation.
- Follow Google's T-5 Model and GPT2.

### 3.2 Objective Function
- ![alt text](/screenshots/image.png)
- CE loss is not distance-aware; classification-based regression loss.

### 3.3 Forecasting
- Predicts token so we dequantize + descale; but use the bin center value for prediction instead.

### 4. Data Augmentation
- TSMixup: convex combinations of time series of pattern mixing.
- KernelSynth: Use Gaussian Processes 

### 5. Evaluation Metrics 
- Weighted Quantile Loss (WQL): Probabilistic forecast eval.
- MASE

### Findings
- Smaller T5 models outperform larger models
- PatchTST still whos competitive results in in-domain & out-of-domain (WQL and MASE)
- Fine tuning into each dataset improves performance. 
- No particular improvement in performance for initializing LLM weights v.s random weights.
- Roughly 10% synthetic mix seems to improve performance for probabilistic evaluation v.s point (MASE) keeps increasing with more synthetic data $\rArr why?$

## Chronos-2


## t-PatchGNN




## Pragma


## PatchTST


## Neural Differential Equations 


## INRs