# Seventh method (tabular ResNet) and activation functions: notes for the slides

This note collects what is needed to update the progress slides. It covers two additions:

1. A short explanation of the activation functions in our neural networks.
2. A seventh method, a **tabular ResNet**, evaluated with the same development folds and test split as the MLP.

Slide numbers in these planning notes refer to the 17-slide progress deck. The final materials use the current slide order and comparison. [Final presentation](../final/CMPE481_Final_Presentation.pdf) · [Seven-method evaluation](../final/seven_method_evaluation.md)

---

## 1. Activation functions

### What our MLP uses

The code is in [models/mlp/classifier.py](../../models/mlp/classifier.py).

- **Hidden layers (128 and 64 units): ReLU**, f(z) = max(0, z). A unit passes positive values unchanged and outputs zero for negative values.
- **Output layer (12 units): softmax.** It turns the 12 position scores into probabilities that sum to 1. It is trained with the cross-entropy loss.
- The activation was fixed. None of the 44 MLP configurations changed it.

**Why ReLU**
- It is cheap to compute.
- Its derivative is 1 for positive inputs, so the activation itself preserves the gradient on that branch.
- Negative inputs give exact zeros, so only part of the network is active for each player.
- A ReLU network is piecewise linear: it splits the input space into many regions and fits a linear rule in each. This is why its boundary is more flexible than logistic regression.
- A unit that consistently receives negative inputs can stop receiving a gradient through ReLU.

The other two networks also build on ReLU. The ResNet below uses ReLU inside its blocks. The FT-Transformer's feed-forward block uses **ReGLU**, a gated variant in which one half of the values is multiplied by the ReLU of the other half ([models/ft_transformer/classifier.py](../../models/ft_transformer/classifier.py)).

### Two alternatives

| | Sigmoid | Tanh |
|---|---|---|
| Formula | σ(z) = 1 / (1 + e^(−z)) | tanh(z) = (e^z − e^(−z)) / (e^z + e^(−z)) |
| Output range | 0 to 1 | −1 to 1 |
| Zero-centered | No | Yes |
| Largest gradient | 0.25 | 1 |
| Main problem | Saturates: for large \|z\| the gradient is almost 0 | Also saturates at large input magnitudes |
| Typical use today | Binary outputs, gates | Recurrent networks (LSTM, GRU) |

- **Sigmoid** squashes any value into 0–1. It was the classic hidden-layer activation. The derivative contributes a factor of at most 0.25 during backpropagation, and near saturation that factor approaches zero. For two classes, softmax gives the sigmoid of the difference between the two class scores.
- **Tanh** is a shifted and stretched sigmoid with outputs between −1 and 1. Its outputs are zero-centered and its derivative is 1 at zero. Its derivative approaches zero for large input magnitudes.

---

## 2. The tabular ResNet

### Why a ResNet and not a CNN

A CNN assumes local structure, such as neighbouring pixels. Our 35 inputs have no natural order, so a convolution over them would be hard to justify. The ResNet is the standard deep baseline for tables from the paper that introduced the FT-Transformer (Gorishniy et al., 2021, "Revisiting Deep Learning Models for Tabular Data").

### Architecture

```
35 inputs -> Dense(width) -> n ResNet blocks -> BatchNorm -> ReLU -> Dense(12, softmax)

ResNet block:  x + Dropout2( Dense(width)( Dropout1( ReLU( Dense(width x factor)( BatchNorm(x) )))))
```

- **Skip connection (x + ...):** each block adds its output to its input, so it only has to learn a *correction*. The shortcut carries the input forward and provides a direct path for gradients.
- **Batch normalization** rescales the values inside the network at every step, which also stabilizes training.

### Training and search

ResNet and MLP use the same outer evaluation splits and inner early-stopping split.
- Adam optimizer, cross-entropy loss and balanced class weights.
- Early stopping on a stratified 10% of each training fold, with patience 15.
- The same five folds, the same macro-F1 selection rule and the same batched search with a frozen plan.

The search ran **20 configurations in 41 minutes**: 4 starting architectures, then 8 single changes, then 8 joint changes. It stopped because the last two batches gained only **+0.0023** macro-F1, below the 0.003 threshold.

| Starting architecture | Width × blocks | Parameters | CV macro-F1 |
|---|---|---|---|
| small | 64 × 1 | 20,172 | 0.6036 |
| base | 128 × 2 | 139,532 | 0.5987 |
| deep | 128 × 4 | 272,396 | 0.5996 |
| wide | 256 × 2 | 541,196 | 0.5950 |

**Selected: `search_01`**, the base architecture with learning rate 0.0003. Its settings: width 128, 2 blocks, hidden factor 2, dropout 0.2, no residual dropout, batch size 64, no L2, early stopping on macro-F1, balanced weights, 139,532 parameters.

### What the search showed

- **Bigger was not better.** The smallest starting network scored highest and the widest scored lowest.
- **The ResNet overfits fast.** The early-stopping loss reaches its minimum around epochs 8–12 and then rises: in fold 1 it goes from 0.72 to 0.87. The selected epochs were 8–36, with a mean of 19.4. The MLP kept a flat loss for about 80 epochs and stopped at epochs 40–65. The selected lower-learning-rate configuration achieved the best development macro-F1.
- **The fold scores vary more** (SD 0.013, against 0.011 for the MLP and 0.005 for logistic regression).
- **Uniform class weights** gave the highest CV accuracy of the search (74.7%) but a lower macro-F1 (0.6040). This is the same trade-off we saw in logistic regression.

---

## 3. Results

### Seven-method comparison

The first six rows are from [six_method_evaluation.md](six_method_evaluation.md). The ResNet row is from [results/resnet](../../results/resnet).

| Method | Trials | CV macro-F1 mean ± SD | Test macro-F1 | Test accuracy | Any-listed hit rate |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 10 | 0.6137 ± 0.0054 | 0.6063 | 73.40% | 88.45% |
| RBF SVM | 30 | 0.6156 ± 0.0057 | 0.6208 | 74.64% | 88.58% |
| Random Forest | 41 | 0.5993 ± 0.0064 | 0.6138 | 75.09% | 88.70% |
| XGBoost | 41 | 0.6174 ± 0.0081 | 0.6222 | 75.26% | 89.44% |
| MLP | 44 | 0.6123 ± 0.0112 | 0.6187 | 74.02% | 89.24% |
| FT-Transformer | 20 | 0.5936 ± 0.0208 | 0.6091 | 73.86% | 88.41% |
| **Tabular ResNet** | **20** | **0.6059 ± 0.0131** | **0.6138** | **73.69%** | **88.49%** |

- The ResNet is **5th of 7 in CV** and ties Random Forest on the test set: 0.61380 against 0.61383.
- All seven test scores lie between 0.606 and 0.622. XGBoost still leads, and the slide 7 sentence ("RBF SVM and MLP were within 0.004 test macro-F1") still holds.

**Test-set note.** The ResNet was added after the six held-out results were known. Its settings were chosen on the development folds only, and the test set was scored once with a guard against a second run. When we resample the test players (1,000 bootstrap samples), the ResNet's test macro-F1 varies with an SD of about 0.010, with a 95% interval of 0.594–0.633. This interval describes the ResNet score on its own. Comparisons between methods require paired differences on the same resampled players.

### Per-position test F1 (ResNet column for slide 9, in the slide's row order)

| GK | LB | CB | RB | CDM | CM | CAM | LM | RM | LW | RW | ST |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.00 | 0.87 | 0.92 | 0.83 | 0.66 | 0.73 | 0.50 | 0.32 | 0.22 | 0.22 | 0.20 | 0.90 |

### Wingers and alternate roles

- The ResNet recovered **19 of 51 left wingers** (37.3% recall) and **14 of 54 right wingers** (25.9% recall). XGBoost recovered 9 and 11.
- This comes at a cost: only **15.6% of its 122 left-winger predictions** were correct. This is the same pattern as LR, SVM, MLP and FT-Transformer. The FT-Transformer still recovered the most left wingers (21 of 51).
- **35 of 105 wingers** were predicted as LM or RM. For 18 of them, the prediction was a listed alternate.
- **359 of 638 primary errors (56%)** matched a listed alternate position. For XGBoost this was 344 of 600.

---

## 4. Suggested slide changes

| Slide | Change |
|---|---|
| 6 · Two neural networks | Keep it. Add a new slide after it for the ResNet (text below). Optionally add the activation slide (text below). |
| 7 · How the six models performed | Retitle to "How the seven models performed". Add the row **Tabular ResNet · 20 · 0.6059 ± 0.0131 · 0.6138 · 73.69%**. The closing sentence stays as it is. |
| 9 · Same roles hard across models | Add a ResNet column with the values in Section 3. The right-hand panel stays (FT-Transformer still recovered the most left wingers). |
| 10 · Alternate roles | Add **Tabular ResNet: 73.69% → 88.49%**. |
| 11–12 · Feature importance | No change. Permutation importance was not computed for the ResNet, so add "ResNet not included" to the footnote. |
| 13 · What we learned | Text below. |
| Appendix | Add the ResNet confusion matrix. It could go next to the MLP and FT-Transformer on slide 16, or on a slide of its own. [results/resnet/held_out/confusion_matrix.png](../../results/resnet/held_out/confusion_matrix.png) uses the repository's alphabetical position order, while the slide matrices use the GK, LB, CB, … order and the green style. To match the slides, redraw it from [predictions.csv](../../results/resnet/held_out/predictions.csv) with the script that made the other slide figures. |

### New slide: "A deeper network: tabular ResNet"

> **Skip connections, same ceiling**
> 35 inputs → 128 units → 2 residual blocks → 12 scores. Each block adds a learned correction to its input.
> Best of 20 trials: learning rate 0.0003, 0.6059 CV macro-F1, 0.6138 test macro-F1.
> Larger versions scored lower. The early-stopping loss rose after about 10 epochs.

Figure: [results/resnet/final_search/learning_curves.png](../../results/resnet/final_search/learning_curves.png), left panel.

Speaker note: "We added a third network, a ResNet for tabular data. Skip connections let us train deeper networks, but the widest version was the worst, and the loss started to rise after about ten epochs. It landed in the same band as the other models, which supports our main finding that extra capacity does not help."

### Optional slide: "Activation functions in our networks"

> **Hidden layers: ReLU, max(0, z).** Fast, and active units keep a full gradient.
> **Output: softmax** over the 12 positions, trained with cross-entropy.
> **Alternatives:** sigmoid (0 to 1) and tanh (−1 to 1) saturate for large inputs and slow down learning in deeper networks.

### Slide 13 text

> **Why were the scores close?** All seven methods used the same 35 inputs and struggled with the same roles. Wingers had few examples, and their crossing and dribbling ratings overlapped with those of wide midfielders.
>
> **How far do the results apply?** We used one FC 25 snapshot and one test split. XGBoost led, with RBF SVM and MLP within 0.004 macro-F1. A firmer ranking would need uncertainty estimates or another snapshot.
>
> **Tuning improved validation macro-F1.** All seven beat their first trial on the same folds. Random Forest, XGBoost, MLP and the ResNet stopped after the last two batches added less than 0.003 macro-F1. The other three reached their planned search limits.

---

## 5. Files

All of these are on the `model/resnet` branch.

| What | File |
|---|---|
| Model and training | [models/resnet/classifier.py](../../models/resnet/classifier.py) |
| Search and test run | [models/resnet/search.py](../../models/resnet/search.py) |
| Held-out evidence files | [models/resnet/report.py](../../models/resnet/report.py) |
| Search plan and record | [search_plan.json](../../results/resnet/final_search/search_plan.json) · [comparison.json](../../results/resnet/final_search/comparison.json) |
| Figures | [search_progress.png](../../results/resnet/final_search/search_progress.png) · [learning_curves.png](../../results/resnet/final_search/learning_curves.png) · [confusion_matrix.png](../../results/resnet/held_out/confusion_matrix.png) |
| Test results | [metrics.json](../../results/resnet/held_out/metrics.json) · [predictions.csv](../../results/resnet/held_out/predictions.csv) · [per_class_metrics.csv](../../results/resnet/held_out/per_class_metrics.csv) · [alternative_position_diagnostic.csv](../../results/resnet/held_out/alternative_position_diagnostic.csv) |
| Dependencies | [requirements-resnet.txt](../../requirements-resnet.txt) |

To reproduce from the project root:

```
.venv/Scripts/python.exe -m models.resnet.search          # development search (about 40 minutes on CPU)
.venv/Scripts/python.exe -m models.resnet.search --test   # held-out test, runs once
.venv/Scripts/python.exe -m models.resnet.report          # per-class, alternate-role and confusion files
```

The shared six-method files ([six_method_evaluation.md](six_method_evaluation.md), [six_method_comparison.csv](six_method_comparison.csv)) were not regenerated. The ResNet numbers above come directly from `results/resnet/`.
