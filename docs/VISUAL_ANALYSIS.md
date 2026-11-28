# Visual analysis — Lab 2 CIFAR-10

## Workflow
Notebook 05: learning curves, accuracy/loss gaps, best observed epoch, TensorBoard. Notebook 06: comparisons, time tradeoff, test metrics, optional confusion matrix and per-class metrics. Notebook 00: presentation dashboard of historical E1–E5. Shared plotting functions: src/visual_analysis.py.

## Chart interpretation
| Chart | Source | Interpretation |
|---|---|---|
| Train/val loss | history.csv | Cross entropy; falling validation loss suggests improvement |
| Train/val accuracy | history.csv | Correct predictions; compare across epochs |
| Generalization gap | history.csv | Train minus val accuracy in percentage points; val minus train loss; negative gap can occur with augmentation and online training metrics |
| Best epoch | history.csv | Highest validation accuracy, tie lower validation loss, then earliest epoch |
| Hyperparameter impact | experiment_summary.csv | E2−E1 architecture, E3−E2 LR, E4−E2 batch, E5−E3 fine-tuning; compare equal epoch budgets |
| Accuracy vs time | experiment_summary.csv | Quality and training cost, hardware-dependent |
| Validation vs test | selected run metrics.json or live test | Independent test check, not selection criterion |
| Weighted precision/recall/F1 | final test metrics | Aggregate quality; cannot infer individual class scores |
| Confusion matrix | actual checkpoint predictions | Rows actual, columns predicted; normalized rows show class recall |
| Per-class metrics | actual checkpoint predictions | Precision, recall, F1, support; macro F1 averages classes |

## Reuse existing runs
Review mode reads historical outputs/runs and outputs/experiment_summary.csv. Full mode in notebooks 04–06 must share RUN_ID and reads outputs/notebook_runs/<RUN_ID>/training. Do not rerun notebook 04 merely to plot existing logs. Run notebook 05 and 06 with the matching mode and RUN_ID; notebook 06 full mode evaluates the selected checkpoint. For optional class analysis set RUN_CLASS_ANALYSIS=True in notebook 06; historical review requires outputs/checkpoints/E5_cpu_1epoch/best_model.pth and CIFAR-10. This performs inference, not training. Notebook 05 also reads CLI E5_finetuning history if present in review mode. Notebook 00 is historical review, not a new-run selection dashboard.

TensorBoard CLI: python -m tensorboard.main --logdir outputs/runs --port 6006
For notebook runs point --logdir to outputs/notebook_runs/<RUN_ID>/training. Event files must exist.

## Recorded baseline
Historical E1–E5 validation accuracy: 82.88%, 87.84%, 83.44%, 87.16%, 92.10%. E5 test accuracy 91.81%, weighted F1 91.78%, validation loss 0.232135, test loss 0.245938. Validation/test accuracy difference 0.29 percentage points. E5−E3 +8.66 pp, E3−E2 −4.40 pp, E4−E2 −0.68 pp, E2−E1 +4.96 pp. These are one-epoch, one-seed observations, not proof of convergence, robustness or causality. No per-class scores can be recovered from aggregate metrics. Do not fabricate missing event logs, checkpoint predictions or epochs. New local runs are not automatically present on GitHub.

## Kernel
Activate project environment and run python -m pip install ipykernel; then python -m ipykernel install --user --name lab2-dl --display-name "Python (Lab2-DL)". Select that kernel. PCA notebook 07 is optional.

## Extended TensorBoard
From project root: `python -m src.tensorboard_review`, then `python -m tensorboard.main --logdir outputs/tensorboard_review --port 6006`. Historical scalars are reconstructed from measured CSV/JSON in a separate timestamped directory, not original event logs. For notebook runs use --runs outputs/notebook_runs/<RUN_ID>/training. Optional inference: `python -m src.tensorboard_review --checkpoint outputs/checkpoints/E5_cpu_1epoch/best_model.pth --config outputs/runs/E5_cpu_1epoch/config.json --graph`. Requires matching checkpoint/config and CIFAR-10. Images, confusion matrix and per-class metrics come from real test inference. New training logs batch loss/accuracy/LR and cumulative throughput every 10 batches and last batch; epoch gaps and duration. Optional config monitor_diagnostics: true adds global gradient norm and sampled trainable weight histograms; monitor_log_interval controls frequency. Diagnostics add overhead. No historical batch or gradient values can be reconstructed. Graph tracing is optional and may fail for some models. Keep historical and new runs separate.
