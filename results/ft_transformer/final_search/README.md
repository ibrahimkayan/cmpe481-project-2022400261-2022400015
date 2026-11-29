# FT-Transformer development results

The model converts each of the 34 numerical features to a learned token and embeds preferred foot as a categorical token. Self-attention operates inside each player row. A learned classification token passes to a 12-position prediction head. The compact architecture follows the tabular FT-Transformer design. [Gorishniy et al., NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/file/9d86d83f925f2149e9edb0ac3b49229c-Paper.pdf)

## Training and model selection

We used the same 35 inputs, 12 primary labels and five stratified development folds as the tree models. Inside each outer training set, a stratified 12% subset determined the epoch count using validation cross-entropy. We then initialized a fresh model, fitted preprocessing on the full outer training set, and trained it for the selected number of epochs. The shared outer validation players supplied the score. Any class weights were computed from the rows used to fit that model.

We froze the candidate order before the search and evaluated **20 configurations** across all five folds. That means **100 scored fold refits**, each preceded by its inner training run. We used mean outer validation macro-F1 for selection and checked gains after batches of four. The search reached its predeclared 20-configuration cap. The gain over the last two batches was +0.001825, with 0.003 as the stopping threshold. [Search plan](search_plan.json) · [All trials](comparison.csv) · [Batch decisions](batch_progress.csv) · [Search curve](search_progress.png)

| Configuration | Mean validation macro-F1 | Fold SD | Mean accuracy |
| --- | ---: | ---: | ---: |
| Baseline | 0.5784 | 0.0123 | 74.58% |
| **width_32_heads_4_balanced** | **0.5936** | **0.0208** | **72.23%** |

| Selected parameter | Value |
| --- | --- |
| token_width | 32 |
| attention_blocks | 1 |
| attention_heads | 4 |
| dropout | 0.1 |
| learning_rate | 0.003 |
| weight_decay | 0.0001 |
| class_weight | balanced |

The selected epoch counts were **19, 7, 18, 12, 25** across folds 1 through 5. We fixed **18 epochs** for the full-development refit, using their median. The dots on the learning curves mark the minimum recorded inner loss. [Learning curves](learning_curves.png) · [Recorded histories](selected_learning_history.json)

## Position-level evidence

Left- and right-winger recall were **29.7%** and **45.2%** on the pooled validation predictions. The model predicted 90 actual wingers as wide midfielders, including 53 whose predicted role was listed as an alternative. [Confusion matrix](validation_confusion_matrix.png) · [Per-class scores](per_class_metrics.csv) · [Alternative-position counts](alternative_position_diagnostic.csv)

## Reproduce

Install `requirements-ft-transformer.txt` in the project's Python 3.12 environment. Prepare the shared dataset using the project README.

```powershell
.\.venv\Scripts\python.exe -m models.ft_transformer.experiments search
.\.venv\Scripts\python.exe -m models.ft_transformer.report development
```

The search can resume from completed development folds in its local cache. The [experiment record](combined_comparison.json) and [selected validation predictions](selected_validation_predictions.csv) contain the full selection evidence.
