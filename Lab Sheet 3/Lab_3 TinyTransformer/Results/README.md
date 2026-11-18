# Results folder

Run `python main.py` from the project root. All generated outputs are saved here:

- `dataset_overview.json`, `sample_stories.txt`, `text_length_analysis.csv`
- `training_history.csv`, `training_loss.png`
- `evaluation_metrics.json`, `generated_stories.txt`, `run_summary.json`
- `model/best_model.pt`, `model/last_model.pt`, `model/config.json`, `model/vocab.json`

The default `python main.py` run also creates `experiment_comparison.csv`,
`experiment_comparison.json`, and one folder per settings experiment. Use `python main.py --skip-experiments` to skip those additional runs.
