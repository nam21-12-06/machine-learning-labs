# Discriminative & Generative Models (DGModel)

This module provides a rigorous theoretical investigation and from-scratch Python implementation of **Discriminative and Generative Models** alongside **Probabilistic Sequence Labeling**. It covers binary text classification via **Logistic Regression** and **Maximum Entropy (Log-Linear) Models** (with GIS, IIS, and Gradient Descent) compared with generative **Naive Bayes**, as well as structured prediction via **Linear-Chain, Tree-Structured, and Skip-Chain Conditional Random Fields (CRFs)** benchmarked against generative (**HMM Baum-Welch**), locally-normalized (**MEMM**), and deep neural (**PyTorch BiLSTM-CRF**) baselines.

---

## Table of Contents

- [Module Overview and Status](#module-overview-and-status)
- [Module Architecture and Artifacts](#module-architecture-and-artifacts)
- [Problem 1: Logistic Regression and Maximum Entropy from Scratch](#problem-1-logistic-regression-and-maximum-entropy-from-scratch)
  - [Mathematical Formulations and Binary Equivalence](#mathematical-formulations-and-binary-equivalence)
  - [Experimental Setup and Preprocessing Protocol](#experimental-setup-and-preprocessing-protocol)
  - [Empirical Benchmark Results](#empirical-benchmark-results)
  - [Visual Diagnostics (Problem 1)](#visual-diagnostics-problem-1)
  - [Discriminative vs. Generative Engineering Analysis](#discriminative-vs-generative-engineering-analysis)
- [Problem 2: Conditional Random Fields for Part-of-Speech (POS) Tagging](#problem-2-conditional-random-fields-for-part-of-speech-pos-tagging)
  - [Mathematical Formulations of Linear-Chain CRFs](#mathematical-formulations-of-linear-chain-crfs)
  - [Cross-Model Sequence Tagging Benchmark](#cross-model-sequence-tagging-benchmark)
  - [Per-Tag Evaluation and Error Analysis](#per-tag-evaluation-and-error-analysis)
  - [Feature Engineering Ablation and Complex Graphical Extensions](#feature-engineering-ablation-and-complex-graphical-extensions)
  - [Visual Diagnostics (Problem 2)](#visual-diagnostics-problem-2)
- [Execution and Reproduction Guide](#execution-and-reproduction-guide)
- [References and Academic Literature](#references-and-academic-literature)

---

## Module Overview and Status

| Problem | Notebook | Domain / Dataset | Key Techniques & Algorithms | Status |
| :---: | :--- | :--- | :--- | :---: |
| **1** | [`logistic_regression_maxent.ipynb`](./logistic_regression_maxent.ipynb) | 20 Newsgroups (`sci.med` vs. `sci.space`, $N=1,977$) | Pure-NumPy Logistic Regression (GD + $L_2$), MaxEnt (GIS, IIS, GD), TF-IDF vs. `StandardScaler`, Naive Bayes Comparison | `Completed` |
| **2** | [`crf_pos_tagging.ipynb`](./crf_pos_tagging.ipynb) | Penn Treebank (`universal_tagset`, 1,400 sents, 12 tags) | Scratch Linear-Chain CRF (Forward-Backward, Viterbi, L-BFGS-B, SGD), HMM (Baum-Welch EM), MEMM, PyTorch BiLSTM-CRF, Tree-CRF, Skip-Chain CRF | `Completed` |

---

## Module Architecture and Artifacts

```text
DGModel/
├── HW_Programming_EL.pdf               # Official coursework specification
├── logistic_regression_maxent.ipynb    # Problem 1: Logistic Regression & Maximum Entropy from Scratch
├── crf_pos_tagging.ipynb               # Problem 2: Conditional Random Fields for POS Tagging
└── README.md                           # Comprehensive module documentation
```

---

# Problem 1: Logistic Regression and Maximum Entropy from Scratch

## Mathematical Formulations and Binary Equivalence

### 1. Binary Logistic Regression ($L_2$-Regularized Gradient Descent)
Models the conditional posterior of class $y_i \in \{0, 1\}$ directly via the sigmoid function:

$$\hat{p}_i = P(y_i = 1 \mid \mathbf{x}_i; \mathbf{w}, b) = \sigma(\mathbf{w}^T \mathbf{x}_i + b) = \frac{1}{1 + \exp\left(-(\mathbf{w}^T \mathbf{x}_i + b)\right)}$$

Minimizing the regularized log-loss objective:

$$\mathcal{L}(\mathbf{w}, b) = -\frac{1}{N} \sum_{i=1}^N \left[ y_i \log(\hat{p}_i) + (1 - y_i) \log(1 - \hat{p}_i) \right] + \frac{\lambda}{2} \Vert \mathbf{w} \Vert_2^2$$

### 2. Maximum Entropy (Log-Linear) Model & Iterative Scaling
Maximizing conditional entropy $H(Y \mid X)$ subject to matching empirical and model feature expectations ($\tilde{E}[f_k] = E_P[f_k]$) yields the exponential family:

$$P_{\boldsymbol{\lambda}}(y \mid \mathbf{x}) = \frac{1}{Z_{\boldsymbol{\lambda}}(\mathbf{x})} \exp\left(\sum_{k=1}^K \lambda_k f_k(\mathbf{x}, y)\right)$$

Three optimization algorithms are implemented strictly from scratch in NumPy:
- **Generalized Iterative Scaling (GIS)**: Scales updates by the global maximum feature mass $C_{\text{GIS}} = \max_i \sum_d x_{id} = 13.42$:
$$\Delta \lambda_{c,d} = \frac{1}{C_{\text{GIS}}} \ln \frac{\tilde{E}[f_{c,d}]}{E_{\boldsymbol{\lambda}}[f_{c,d}]}$$
- **Improved Iterative Scaling (IIS)**: Replaces the worst-case constant $C_{\text{GIS}}$ with per-document feature sum $f^\#(\mathbf{x}_i) = \sum_d x_{id}$, solving the auxiliary equation via vectorized Newton-Raphson iterations.
- **Gradient Descent (MaxEnt GD)**: Directly optimizes the $L_2$-regularized multinomial negative log-likelihood.

In the binary setting ($\mathcal{Y} = \{0, 1\}$), setting $\mathbf{w} = \boldsymbol{\lambda}_1 - \boldsymbol{\lambda}_0$ establishes algebraic equivalence between Binary Logistic Regression and MaxEnt, verified empirically by a **$r = 0.996715$ Pearson weight correlation** between `ScratchLogisticRegression` and `ScratchMaxEnt(method='gd')`.

---

## Experimental Setup and Preprocessing Protocol

- **Dataset**: 20 Newsgroups (`sci.med`: 990 docs, `sci.space`: 987 docs; total $N = 1,977$).
- **Stratified Split**: 70% Training ($N_{\text{tr}} = 1,383$), 30% Testing ($N_{\text{te}} = 594$), `random_state=42`.
- **Feature Engineering**: `TfidfVectorizer(max_features=1000, stop_words='english')` fitted exclusively on training text ($94.70\%$ sparsity, $L_2$-normalized document vectors). Additionally evaluated Z-score standardization via `StandardScaler()` (range $[-1.75, 36.47]$) to analyze optimizer conditioning and GIS/IIS non-negativity constraints.

---

## Empirical Benchmark Results

| Model Architecture | Paradigm | Test Acc (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC (%) | Final Loss | Train Time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogReg GD (TF-IDF)** | Discriminative | 96.63 | 97.27 | 95.96 | 96.61 | 99.34 | 0.3456 | 746.67 |
| **LogReg GD (`StandardScaler`)** | Discriminative | 97.14 | 96.98 | 97.31 | 97.14 | 99.59 | 0.0431 | 711.92 |
| **MaxEnt GIS (TF-IDF, 250 it)** | Discriminative | **98.15** | **98.64** | **97.64** | **98.14** | **99.77** | **0.0145** | 16,568.79 |
| **MaxEnt IIS (TF-IDF, 60 it)** | Discriminative | 97.64 | 97.97 | 97.31 | 97.64 | 99.56 | 0.0188 | 16,884.99 |
| **MaxEnt GD (TF-IDF, 300 it)** | Discriminative | 96.97 | 97.29 | 96.63 | 96.96 | 99.44 | 0.2163 | 19,251.22 |
| **`MultinomialNB` (TF-IDF)** | Generative | 96.97 | 96.66 | 97.31 | 96.98 | 99.57 | N/A | 69.02 |
| **`GaussianNB` (`StandardScaler`)** | Generative | 97.47 | 97.32 | **97.64** | 97.48 | 98.41 | N/A | **31.86** |

---

## Visual Diagnostics (Problem 1)

`logistic_regression_maxent.ipynb` embeds 4 high-DPI base64 figures:
1. **Figure 1: Exploratory Data Analysis**: Stratified 70/30 split balance, log-scale document length distributions, and TF-IDF $L_1$ row-sum distribution ($C_{\text{GIS}} = 13.42$).
2. **Figure 2: Convergence Speed Analysis**: Full 300-step loss curves and zoomed 60-step early convergence comparing GIS, IIS, MaxEnt GD, and LogReg GD (demonstrating IIS's rapid per-iteration convergence vs. GIS's conservative steps).
3. **Figure 3: Multi-Metric Benchmark Dashboard**: Grouped bar comparisons, log-scale wall-clock training latency, ROC curves ($\text{AUC} = 99.77\%$ for MaxEnt GIS), and Confusion Matrix.
4. **Figure 4: Feature Attribution & Weight Alignment**: Top positive (`space`, `moon`, `sky`, `orbit`, `palmer`) and negative (`med`, `krillean`, `ear`, `portal`, `surgery`) tokens, plus scatter verification of binary LogReg vs. MaxEnt weights ($r = 0.9967$).

---

## Discriminative vs. Generative Engineering Analysis

- **Optimization Trade-Offs**: `StandardScaler` improves LogReg GD convergence ($96.63\% \to 97.14\%$) via better Hessian conditioning, but introduces negative values incompatible with GIS/IIS constraints. IIS converges in $4\times$ fewer iterations than GIS ($60$ vs. $250$) by using per-document feature sums $f^\#(x_i)$.
- **Discriminative vs. Generative**: Generative `GaussianNB` ($31.86$ ms) and `MultinomialNB` ($69.02$ ms) train in a single closed-form pass and converge quickly on small $N$, whereas discriminative MaxEnt GIS ($98.15\%$, $\text{AUC}=99.77\%$) achieves higher asymptotic accuracy by making zero feature-independence assumptions over correlated TF-IDF n-grams.

---

# Problem 2: Conditional Random Fields for Part-of-Speech (POS) Tagging

## Mathematical Formulations of Linear-Chain CRFs

For an input sequence $\mathbf{x} = (w_1, \dots, w_T)$ and POS tag sequence $\mathbf{y} = (y_1, \dots, y_T)$, a globally normalized **Linear-Chain CRF** defines:

$$p(\mathbf{y} \mid \mathbf{x}) = \frac{1}{Z(\mathbf{x})} \exp\left( \sum_{t=1}^T \sum_{k=1}^K \lambda_k f_k(y_t, y_{t-1}, x_t) \right)$$

- **Log-Space Forward-Backward Algorithm**: Computes exact log-partition $\log Z(\mathbf{x})$, node marginals $p(y_t \mid \mathbf{x})$, and pairwise transition marginals $p(y_{t-1}, y_t \mid \mathbf{x})$ without numerical underflow.
- **Viterbi Dynamic Programming**: Decodes the globally optimal sequence $\hat{\mathbf{y}} = \arg\max_{\mathbf{y}} p(\mathbf{y} \mid \mathbf{x})$ in $\mathcal{O}(T \cdot S^2)$.
- **Dataset & Binary Feature Encoding**: Evaluated on $1,400$ aligned sentences from NLTK Penn Treebank (`universal_tagset`, 12 POS tags): $1,050$ training sentences ($26,905$ tokens) and $350$ test sentences ($8,589$ tokens), producing a sparse binary feature matrix $\Phi_{\text{tr}} \in \{0, 1\}^{26905 \times 19896}$.

---

## Cross-Model Sequence Tagging Benchmark

| Sequence Model Architecture | Normalization / Learning Paradigm | Token Acc (%) | Macro F1 (%) | Weighted F1 (%) | Train Time (s) | Infer Time (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **HMM (Baum-Welch EM)** | Generative Joint $P(\mathbf{x}, \mathbf{y})$ (5 EM iters) | 83.34 | 81.39 | 83.48 | 13.49 | 302.96 |
| **PyTorch BiLSTM-CRF** | Neural Embeddings + BiLSTM + Global CRF | 89.23 | 89.32 | 89.48 | 27.27 | 1,447.28 |
| **Scratch Linear-Chain CRF (SGD)** | Global Conditional (12 Mini-Batch Epochs) | 95.44 | 95.39 | 95.38 | 31.74 | 344.64 |
| **MEMM (Local Log-Linear)** | Local Per-Step $P(y_t \mid y_{t-1}, x_t)$ | 95.65 | 95.60 | 95.62 | 13.01 | 949.91 |
| **Scratch Linear-Chain CRF (L-BFGS-B)** | Global Conditional (Exact FB + L-BFGS) | **95.70** | **95.64** | **95.71** | 78.85 | 280.31 |
| **`sklearn-crfsuite` (Reference)** | Global Conditional (C++ L-BFGS Verification) | **95.97** | **96.02** | **95.96** | **7.38** | **121.63** |

- **Exactness Verification**: Scratch Linear-Chain CRF achieves **$98.07\%$ token-level prediction agreement** with `sklearn-crfsuite`.
- **HMM Baum-Welch Convergence**: Mean training log-likelihood increases monotonically across EM iterations: `[-162.101, -160.011, -158.825, -157.848, -157.042]`.

---

## Per-Tag Evaluation and Error Analysis

Evaluating Scratch Linear-Chain CRF (L-BFGS-B) across all 12 Universal POS tags on $8,589$ test tokens:

| POS Tag | Precision (%) | Recall (%) | F1-Score (%) | Support |
| :---: | :---: | :---: | :---: | :---: |
| **`.`** (Punctuation) | 100.00 | 99.90 | 99.95 | 963 |
| **`PRON`** (Pronoun) | 100.00 | 100.00 | **100.00** | 261 |
| **`X`** (Other / Foreign) | 100.00 | 99.65 | 99.83 | 576 |
| **`DET`** (Determiner) | 99.07 | 99.33 | 99.20 | 750 |
| **`CONJ`** (Conjunction) | 98.06 | 99.51 | 98.78 | 203 |
| **`NUM`** (Numeral) | 98.85 | 98.47 | 98.66 | 261 |
| **`ADP`** (Adposition) | 96.80 | 96.69 | 96.74 | 845 |
| **`PRT`** (Particle) | 96.50 | 95.02 | 95.75 | 261 |
| **`NOUN`** (Noun) | 94.80 | 95.84 | 95.32 | 2,454 |
| **`VERB`** (Verb) | 95.49 | 93.14 | 94.30 | 1,181 |
| **`ADV`** (Adverb) | 86.39 | 87.59 | 86.99 | 290 |
| **`ADJ`** (Adjective) | 82.05 | 82.35 | 82.20 | 544 |

- **Most Frequently Confused Tag Pairs**: `ADJ -> NOUN` (62 errors), `VERB -> NOUN` (56 errors), `NOUN -> ADJ` (56 errors), `NOUN -> VERB` (31 errors), `VERB -> ADJ` (18 errors), and `ADV -> ADJ` (15 errors)—stemming primarily from pre-nominal noun modifiers and participial adjectives.

---

## Feature Engineering Ablation and Complex Graphical Extensions

### 1. Feature Engineering Ablation Study (Task e)

| Feature Engineering Configuration | Vocabulary Size | Token Acc (%) | Macro F1 (%) | Marginal Gain ($\Delta$ Acc) |
| :--- | :---: | :---: | :---: | :---: |
| **1. Unigrams Only** (`word.lower`) | 5,304 | 90.69 | 90.54 | Baseline |
| **2. + Context Window** (`prev`, `next`, `BOS`/`EOS`) | 15,848 | 92.57 | 92.25 | +1.88% |
| **3. + Morphology (Full)** (`pref`, `suff`, `cap`, `digit`) | 19,896 | **95.70** | **95.64** | **+3.13%** |
| **4. BiLSTM-CRF (Automatic Neural Reps)** | 5,305 | 89.23 | 89.32 | Learns embeddings without manual templates |

### 2. Extension to Tree-Structured and Skip-Chain CRFs (Task f)

| Graphical Topology | Edge Structure & Inference Algorithm | Token Acc (%) | Macro F1 (%) | Train Time (s) | Infer Time (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Linear-Chain CRF** | Adjacent pairs $(t-1, t)$; Exact Forward-Backward + Viterbi | **95.70** | **95.64** | **78.85** | 280.31 |
| **Tree-Structured CRF** | Penn Treebank parse edges; Exact Tree Belief Propagation | 95.33 | 95.11 | 98.56 | **257.38** |
| **Skip-Chain CRF** | Linear + Skip-2 + Repeated-word edges; Damped Loopy BP (Bethe) | 94.75 | 94.69 | 85.93 | 390.61 |

---

## Visual Diagnostics (Problem 2)

`crf_pos_tagging.ipynb` embeds 5 high-DPI base64 figures:
1. **Figure 1: Penn Treebank EDA**: Universal POS tag frequency bar chart and sentence length distribution.
2. **Figure 2: Multi-Model Performance & Error Matrix**: Accuracy/Macro-F1 comparison across 6 models, per-tag F1 horizontal breakdown, and row-normalized $12 \times 12$ Confusion Matrix.
3. **Figure 3: Learned State Transition Matrices**: Side-by-side heatmaps comparing Scratch Linear-Chain CRF ($\psi_{\text{trans}}$), HMM Baum-Welch ($\log A_{ij}$), and PyTorch BiLSTM-CRF ($T_{ij}$).
4. **Figure 4: Feature Engineering Ablation & Optimizer Convergence**: Progressive accuracy/F1 gains across feature sets and L-BFGS-B vs. Mini-Batch SGD NLL loss trajectories.
5. **Figure 5: Complex CRF Topologies**: Structural comparison of Linear-Chain, Tree-Structured, and Skip-Chain CRFs alongside the learned identical-word long-range skip potential matrix.

---

## Execution and Reproduction Guide

### Dependencies
```bash
pip install numpy pandas scipy matplotlib seaborn scikit-learn nltk torch sklearn-crfsuite python-crfsuite
```

### Reproducing Experiments
- **Problem 1**: `jupyter notebook logistic_regression_maxent.ipynb`
  - **Cell 2**: Loads 20 Newsgroups (`sci.med` vs. `sci.space`), fits TF-IDF (`max_features=1000`), and renders Figure 1.
  - **Cell 3**: Defines `ScratchLogisticRegression` and `ScratchMaxEnt` (GIS, IIS, GD).
  - **Cell 4–7**: Trains all 7 discriminative & generative models and renders Figures 2, 3, and 4.
- **Problem 2**: `jupyter notebook crf_pos_tagging.ipynb`
  - **Cell 2**: Loads aligned Penn Treebank tagged/parsed sentences, constructs sparse binary vectors, and renders Figure 1.
  - **Cell 3–5**: Trains Scratch Linear-Chain CRF (L-BFGS-B & SGD), `sklearn-crfsuite`, HMM (Baum-Welch), MEMM, and BiLSTM-CRF; renders Figures 2 and 3.
  - **Cell 6–7**: Executes feature ablation, Tree-Structured CRF, and Skip-Chain CRF; renders Figures 4 and 5.

---

## References and Academic Literature

- Berger, A. L., Della Pietra, S. A., & Della Pietra, V. J. (1996). A maximum entropy approach to natural language processing. *Computational Linguistics*, 22(1), 39-71.
- Lafferty, J., McCallum, A., & Pereira, F. C. N. (2001). Conditional random fields: Probabilistic models for segmenting and labeling sequence data. *ICML*, 282-289.
- Sutton, C., & McCallum, A. (2012). An introduction to conditional random fields. *Foundations and Trends in Machine Learning*, 4(4), 267-373.
- McCallum, A., Freitag, D., & Pereira, F. (2000). Maximum entropy Markov models for information extraction and segmentation. *ICML*, 591-598.
- Huang, Z., Xu, W., & Yu, K. (2015). Bidirectional LSTM-CRF models for sequence tagging. *arXiv preprint arXiv:1508.01991*.
- Course Lecture Notes: `HW_Programming_EL.pdf` (HCMUT Machine Learning Coursework).
