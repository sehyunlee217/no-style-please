# Survey Readings

### [1. A survey of transformer networks for time series forecasting](/Users/seunghyunlee/Desktop/notes/time_series/papers/timeseries-survey.pdf)
- Transformers --> non-stationary data/long input horizons
- Data specifications: temporal dependence (sequential nature), trend (long-term forecasts)
- Seasonality, Cyclic behavior (similar to seasonality but longer, variable terms, external influences)
- Stationarity (constant mean/variance)
- Level of autocorrelation
- Data inputation, interpolation (missing data)

#### Transformer Adaptation to Time Series
- positional encoding (sinusodial encoding --> more expressive encoding mechanisms)
- reduce computation --> more efficient attention variants 
- aggregated external variables (weather/macro-economics) --> regularization/dropout/curriculum learning

#### Time Series Evaluation Metrics
![Time series survey](../figures/timeseries-survey1.png)

#### Learning Paradigms
- Supervised (large-scale pretraining on large datasets)
- Unsupervised (anomaly detection)
- **Semi-Supervised**: small set of labeled + large pool of unlabeled data
- **Self-Supervised**
- RL Transformers

#### Transformer Variants for TS
- Temporal Fusion Transformers (Gated ResNet + Variable Selection)
- Informer: New attn. mechanism
- **Time Series Transformer: Learnable pos. encoding + dense self-attention (DPT?)**
- PyraFormer: Multi-scale / hierarchical pyramidal structure
- Chronos: LLM-scale pretraining (leverage pretrained LLM)

#### Challenges
- Computational Scalability / Cost for training
- Need for Large Datasets (Insufficient datasets)
- Difficulty for Foundational Model that generalizes OOD
- Overfitting, Instability, Hyperparameter Tuning
- Interpretability / Explainability (Internal logic needs to be explained across temporal/variable/contextual dims.)

#### Future Outlooks
- Domain Adaptation
- Hybrid + Model Fusion 
- Adaptation of attention mechanism to focus on relevant time points

# Paper Readings

## [Are Transformers Effective for Time Series Forecasting?](/Users/seunghyunlee/Desktop/notes/time_series/papers/DLinear.pdf)
- IMS: Iterative-Multi-Step Prediction | DMS: Direct-Multi-Step Prediction
- Decomposition: Seasonal-Trend Decomposition, Moving Average Kernels (Smoothing)
- Positional Embedding/Encoding to preserve temporal context
- Sparse Self-Attention Mask --> O(NlogN)
- Issues with Transformer Architecture: permutation-invariant self-attention mechanism
- Transformer-based methods haed worse performance on Exchange-Rate data; sudden change in noise in training data bias --> significant accuracy degradation.
- **Tranformer-based method have deteriorating/stable performance when look-back window size increases; Linear LTSF-Linear is boosted with increase of look-back window size --> Transformer overfitting to temporal noises rather than information if given longer sequecne.**
- When order of input sequence is shuffled, not a big change in transformer-based model performance --> limited learning of temporal positions/signal.
- ARIMA, statistical methods on non-transformer-based TSF solutions / RNN / CNN

## [Temporal Fusion Transformers](/Users/seunghyunlee/Desktop/notes/time_series/papers/Temporal_Fusion_Transformers.pdf)
- Combination of heterogeneity of static covariate data sources (holiday dates, historic data, location...) makes it difficult for TSF.
- Post-hoc interpretability metrics (LIME, SHAP) are poor explanation qualities.
- **TFT:** static covariate encoders / gating mechanisms / seq2seq layer for known/observed inputs / temporal self-attention decoder for long term dependencies.
- **Outcome:**  identify globally important variables / persistent temporal patterns / significant events.
- Quantile Regression (10/50/90 percentiles): $\hat{y}_{i, t+\tau}(q,t,\tau)$
- Architecture: 
    1) Gating Residual Network (GRN ~ ResNet but with learned gate) for Variable Selection; (past/future/static) have different network weights
    2) Static Covariate Encoders: Static features --> encode context vectors
    3) Temporal Processing: Masked Multi-Head Self Attention
- Entity Embeddings: categorical variables | Linear transformations: continuous variables.
- GRN --> SoftMax --> Weights for variable importance; each variable has its own GRN; weights shared across $t$. 
- Encorporate context vector from static variables
- ### Interpretable $MHA (Multi-Head Attention)$
  - modify $MHA$ to share $V$ instead of having $V_{h}$ for each head; then take average.
  - Ensemble over attention weights into combined $\hat{A}$
- ### Temporal Fusion Decoder
  - Known Past Values $\rArr$ LSTM Encoder; Future known inputs $\rArr$ LSTM Decoder
  - Decoder starts from the last $h, c$ from LSTM Encoder
  - Output: Features for $\phi(t,n) \in \{\phi(t, -k), ...,\phi(t, \tau_{max})\}$
  - Also acts as positional encoding
- ### Static Enrichment Layer
  - $\theta(t,n) = GRN(\phi(t,n), c)$
- ### Temporal Self-Attention Layer 
  - $\Theta(t) = [\theta(t,n), ... \theta(t, \tau_{max})] \rightarrow MHA$
  - Pick up additional long-term dependencies that LSTM cannot pickup.
- Loss: Minimize Quantile Loss (P50/P90 Risk)

## Autoformer
## Pyraformer

## [A TIME SERIES IS WORTH 64 WORDS: LONG-TERM FORECASTING WITH TRANSFORMERS](/Users/seunghyunlee/Desktop/notes/time_series/papers/PatchTST.pdf)
- ### Intro:   
  - Patching $\rArr$ Reduction on time & space complexity, longer lookback window
  - Independent Forward Passes; Same Transformer backbone.
  - Vanilla Transformer Encoder $\rArr z^{i} \in \R^{D \times N}$ 
  - Loss: MSE Loss over each channel and averaged over $M$ time series.
  - Instance Normalization in the inputs.
- ### Masked Encoder:
  - Same Transformer Encoder as supervised without prediction head + $D \times P$ linear layer.
  - Non-Overlapping Patches; random subset of patches to mask.
  - Question: Learning of sequential autoregressive representations..? don't we ignore temporal signals here if we mask random patches even if we have positional encodings?
  - **Channel Independence + shared encoder weights + Linear Layer $\rArr$ input/output has same dimensions $\R^{N \times P}$ 
  - **Allows for pre-training datasets to be a diverse range of variables.**
- ### Training:
  - 100 Epochs Self-Supervised Pretraining $\rArr$ Supervised Training 
    - a. Linear Probing (Fine-Tuning just the head): 20 epochs for model head; other frozen
    - b. end-to-end fine tuning: entire network for 20 epochs.
      - Effective 2-Step training approach.
- ### Results:
  - Transfer Learning: Pre-Train on Electricity $\rArr$ Fine-tune on others have worse results; OOD
- ### Ablation:
  - Longer receptive field (Look-back window) reduces MSE scores for PatchTST.
- ### Further Works:    
  - Ideal Patch Length for each dataset? 
  - Instance Normalization has very positive effect.
  - Channel Indepedence causes less overfitting


## TiDE
## Scaleformer
## TimesFM
## OOD-survey

