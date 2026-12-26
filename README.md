# FACT-Rank

**Identifying manipulated faces and words in captioned news photographs**

Mohammad Olid Ali Akash · BRAC University  
Liza Akter · Ahsanullah University of Science and Technology

[Experiment notebook](notebooks/FACT_Rank_experiments.ipynb) · [Source code](code/factrank) · [Results](results/tables) · [Offline verification](#offline-verification)

Given a photograph and its caption, FACT-Rank estimates whether the pair was manipulated, predicts the manipulation types, localizes a manipulated face and marks edited word pieces. The face expert ranks candidate boxes alongside a “no manipulated face” option. A separate caption expert uses visual features and ELECTRA. The system fits the fusion model and selects thresholds on the validation split.

## Main findings

The [DGM4 benchmark](https://huggingface.co/datasets/rshaojimmy/DGM4) contains 50,705 test pairs. The table reports percentages from [Table 5](results/tables/Table5_results.csv). The single-model column gives the mean and sample standard deviation across seeds 42, 43 and 44. The ensemble combines predictions from those three runs.

| Task | Metric | Single model | Ensemble | Ensemble 95% CI |
|---|---|---:|---:|---:|
| Pair detection | ROC AUC | 96.77 ± 0.01 | 97.07 | 96.95–97.20 |
| Manipulation type | Mean average precision | 93.68 ± 0.16 | 94.41 | 94.19–94.64 |
| Face localization | Mean IoU | 87.14 ± 0.05 | 87.52 | 87.31–87.76 |
| Word localization | Micro F1 | 75.81 ± 0.17 | 76.72 | 76.25–77.20 |

Mean intersection over union (IoU) includes authentic images. A correct no-box prediction on an authentic image receives 1. For a separate analysis of which face the system selects in group photographs, see [Table 8](results/tables/Table8_face_selection.csv).

![Face selection across baseline rules and FACT-Rank](results/figures/Fig2_face_selection.png)

On the 2,000-pair robustness sample, the percentage of pairs with IoU above 0.5 fell from 91.95% on unchanged images to 79.00% after blurring. Treat predictions as statistical evidence. Errors are possible, especially when image quality changes.

## Offline verification

From the folder containing this README, run the following commands with Python 3.10 or newer. The check uses NumPy and the archived arrays. It requires no GPU, model downloads or dataset access.

```bash
python -m pip install numpy
python check_results.py
```

The [script](check_results.py) checks the 11 module hashes against the original run, recomputes all 12 single-model means and sample standard deviations from the per-seed table, and selects word thresholds on validation predictions before scoring the test set. It also checks mean IoU, IoU50, IoU75 and word F1 for each image condition. The expected final message is **All selected checks passed.**

These checks cover selected results. They do not reproduce training, confidence intervals, ablation tests or all detection metrics. NumPy versions can differ in how they order tied scores during threshold selection.

## Guide to the evidence

Numbering follows the notebook. Open any CSV directly in GitHub.

| Notebook sections | Exported evidence |
|---|---|
| 4–6 · Data and candidates | [Splits](results/tables/Table1_dataset.csv), [overlap](results/tables/Table2_split_overlap.csv), [proposals](results/tables/Table3_proposals.csv), [synthetic swaps](results/tables/S1_Table_caption_swaps.csv) |
| 7 · Training | [Model selection](results/tables/Table4_model_selection.csv), [epoch history](results/tables/S2_training_history.csv), [34 run records](results/run_records.json) |
| 8 · Test evaluation | [Main metrics](results/tables/Table5_results.csv), [per-seed scores](results/tables/S3_results_per_seed.csv), [manipulation types](results/tables/Table6_manipulation_types.csv), [candidate sources](results/tables/Table7_proposal_source.csv) |
| 9–10 · Face selection | [Baselines](results/tables/Table8_face_selection.csv), [subgroups](results/tables/Table9_subgroups.csv) |
| 11–12 · Controlled experiments | [Face ablations](results/tables/Table10_ablation_face_expert.csv), [caption ablations](results/tables/Table10_ablation_caption_expert.csv), [unseen generators](results/tables/Table11_unseen_generators.csv) |
| 13–16 · Robustness and cost | [Corruptions](results/tables/Table12_robustness.csv), [cost](results/tables/Table13_cost.csv), [figures](results/figures) |

## Repeating the experiments

1. Open the [notebook](notebooks/FACT_Rank_experiments.ipynb) in a fresh Kaggle session with internet access and two T4 GPUs. The [recorded environment](results/summary.json) used Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0, timm 1.0.30 and Transformers 5.20.2. The archived run took about 10.1 hours. Runtime depends on hardware and download speed.
2. Obtain access to [DGM4 by Shao et al.](https://huggingface.co/datasets/rshaojimmy/DGM4) under its terms. The notebook can download the data or locate an attached dataset containing metadata/train.json and the eight archives listed in [config.json](results/config.json). If authentication is needed, use a Kaggle secret named HF_TOKEN. Keep credentials out of the notebook.
3. Run sections 1–7 in order. Section 1 installs missing packages in the Kaggle environment. Section 2 writes the same modules as the archived source package. Section 3 checks the configuration and runs unit tests. Section 4 removes 51,015 exact duplicate training records, leaving 157,169 training pairs. Validation and test splits retain their released sizes.
4. Run sections 8–16 to regenerate evaluations and plots. Section 17 is an optional local demonstration. Photograph display is disabled by default. Section 18 exports the run archive. Keep the generated checkpoints separately for later inference.

## Scope of this release

The [caption predictions](results/runs) cover validation and test splits for seeds 42, 43 and 44. The [robustness arrays](results/robustness.npz) contain per-pair results for five image conditions. These files support all offline checks above. The [34 run records](results/run_records.json) preserve run settings, histories and selection outcomes.

For face localization, this release provides the evaluation code, tables and figures. Recomputing the full face metrics or ablation comparisons from individual predictions requires rerunning the notebook through sections 6–13 to generate candidate boxes and predictions. The compact release omits those larger arrays, network checkpoints, serialized fusion objects, raw DGM4 media, individual demonstrations, duplicate TIFF figures and runtime logs. Consult the dataset and pretrained model providers for their respective terms.
