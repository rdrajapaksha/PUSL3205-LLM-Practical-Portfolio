# Lab 03 results index

[← Lab 03 documentation](../../README.md)

The recorded baseline run used 1,500 TinyStories training examples and 200 validation examples. It completed five epochs on the CPU with a 621,824-parameter model.

| Result | File | Recorded value or purpose |
|---|---|---|
| Evaluation metrics | [`evaluation_metrics.json`](evaluation_metrics.json) | Validation loss 1.611362; perplexity 5.009629 |
| Run configuration and summary | [`run_summary.json`](run_summary.json) | Dataset, training settings, model size and checkpoint paths |
| Training history | [`training_history.csv`](training_history.csv) | Per-epoch training and validation loss |
| Training curve | [`training_loss.png`](training_loss.png) | Baseline loss chart |
| Settings comparison | [`experiment_comparison.csv`](experiment_comparison.csv) | Baseline, fewer layers, fewer heads and more epochs |
| Experiment chart | [`experiments_val_loss.png`](experiments_val_loss.png) | Validation-loss comparison for the saved experiments |
| Text-length analysis | [`text_length_analysis.csv`](text_length_analysis.csv) | Story character lengths and split labels |
| Story-length chart | [`story_length_histogram.png`](story_length_histogram.png) | Distribution of story character lengths |
| Generated text | [`generated_stories.txt`](generated_stories.txt) | Sample stories produced by the saved run |
| Checkpoints and vocabulary | [`model/`](model/) | Best/last weights, vocabulary and model config |

<<<<<<< HEAD
## 1. Project structure

```text
tiny_transformer_lab/
│
├── main.py                         # Runs the complete main lab workflow
├── chat_app.py                     # Optional Gradio story/chat interface
├── config.json                     # Dataset, model, training and generation settings
├── requirements.txt                # Required Python packages
├── requirements-chat.txt           # Required packages plus optional Gradio
├── README.md                       # This guide
│
├── tiny_transformer_lab/
│   ├── __init__.py
│   ├── config.py                   # Configuration loading and validation
│   ├── data.py                     # Hugging Face loading, exploration and tokenization
│   ├── model.py                    # Decoder-only Transformer architecture
│   ├── training.py                 # Training, validation, metrics and loss plot
│   ├── generation.py               # Story generation and checkpoint loading
│   ├── experiments.py              # Layer/head/epoch experiments
│   └── chat_app.py                 # Gradio interface implementation
│
├── tests/
│   └── test_model.py               # Offline model and data-shape tests
│
└── Results/                        # All generated outputs are written here
    └── README.md
```

## 2. Requirements

- Python 3.10 or newer is recommended.
- An internet connection is needed for the first run to load the selected TinyStories subsets from Hugging Face.
- A CUDA GPU is helpful but not essential. The project also supports Apple Silicon MPS and CPU.
- Allow some disk space for the downloaded dataset cache and model checkpoints.

## 3. Installation

Open a terminal in the project root folder (the folder containing `main.py`). Create and activate a virtual environment.

### Windows PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks environment activation, you can run the Python executable inside `.venv` directly, or use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### PyTorch installation note

The Transformer architecture is implemented directly with PyTorch modules; Hugging Face `datasets` is used to load TinyStories. The `requirements.txt` file installs a standard PyTorch build. For a CUDA-enabled NVIDIA GPU, use the installation command recommended by the official PyTorch installation selector for your operating system and CUDA version, then install the remaining packages from `requirements.txt` if needed.

## 4. Run the complete main lab

Run this command from the project root:

```bash
python main.py
```

The script performs the main workflow in order:

1. Loads the `train` and `validation` splits from `roneneldan/TinyStories` using streaming, selecting only the configured number of stories.
2. Explores the text, saves five sample stories, and calculates story-length statistics.
3. Builds a character-level vocabulary with `<PAD>`, `<UNK>`, `<BOS>` and `<EOS>` special tokens.
4. Converts text into input and shifted target sequences for next-character prediction.
5. Builds and initializes a decoder-only Transformer with token/position embeddings, masked multi-head self-attention, feed-forward layers, residual connections and layer normalization.
6. Trains with cross-entropy loss and AdamW, using backpropagation and gradient clipping.
7. Records training/validation losses and creates a loss-curve plot.
8. Calculates validation cross-entropy loss and perplexity.
9. Generates sample stories from prompts such as `Once upon a time`.
10. Runs compact experiments that change Transformer layers, attention heads and epochs.
11. Saves the trained model, its vocabulary and configuration.

The first run requires network access. The dataset is streamed and only the subset in `config.json` is retained in memory; the full dataset is not intentionally downloaded by this script.

## 5. Run settings experiments (Lab Sheet task 10)

The default `python main.py` command already runs the three settings experiments after the main training/evaluation workflow. These compare Transformer depth, attention-head count and number of epochs:

- `fewer_layers`: reduces the number of Transformer blocks.
- `fewer_attention_heads`: reduces the number of attention heads.
- `more_epochs`: trains for more epochs than the main baseline model.

Each experiment saves its own training history, loss curve, checkpoint and JSON result under `Results/experiments/`. The combined comparison is saved as `Results/experiment_comparison.csv` and `Results/experiment_comparison.json`. To skip these extra runs and complete only the main training/evaluation/generation workflow, run `python main.py --skip-experiments`.

These experiments use a limited number of batches per epoch (controlled by `experiment_max_batches`) to keep the comparison manageable. They demonstrate the effect of changing settings; they are not intended to be a definitive, compute-matched scientific benchmark. For a more rigorous comparison, increase the experiment batch limit and keep the data, training budget and random seed consistent.

## 6. Optional Gradio interface

Install the additional Gradio dependency:

```bash
pip install -r requirements-chat.txt
```

First complete training with `python main.py`. Then run:

```bash
python chat_app.py
```

Gradio prints a local URL in the terminal. Open that URL in a browser and enter a story prompt. The interface uses the saved `Results/model/best_model.pt` checkpoint. A public sharing link is not enabled by default. Use `python chat_app.py --share` only when you intentionally want to create one.

## 7. Results folder — all generated files

The program writes its outputs inside `Results/` in the project directory.

```text
Results/
├── dataset_overview.json             # Dataset counts and text-length statistics
├── sample_stories.txt                # First five training stories for inspection
├── text_length_analysis.csv          # Character length of every selected story
├── training_history.csv              # Epoch-wise training and validation loss
├── training_loss.png                 # Loss curves
├── evaluation_metrics.json            # Validation loss and perplexity
├── generated_stories.txt              # Generated sample stories
├── run_summary.json                   # Configuration and main run summary
├── experiment_comparison.csv          # Created when --experiments is used
├── experiment_comparison.json         # Created when --experiments is used
├── model/
│   ├── best_model.pt                  # Checkpoint with the lowest validation loss
│   ├── last_model.pt                  # Checkpoint from the final epoch
│   ├── config.json                    # Saved model/training configuration
│   └── vocab.json                     # Character-to-ID vocabulary
└── experiments/                       # Created when --experiments is used
    ├── fewer_layers/
    ├── fewer_attention_heads/
    └── more_epochs/
```

`Results/` initially contains only this explanatory README. The actual experiment outputs appear there after a successful run. Do not expect genuine loss values or generated stories before training has been executed.

![Loss Curve](results/loss_curve.png)

## 8. Change model/training settings

Edit `config.json` before running the program. Important settings include:

| Setting | Meaning | Default |
|---|---|---:|
| `train_samples` | Number of training stories selected | 1500 |
| `validation_samples` | Number of validation stories selected | 200 |
| `block_size` | Number of previous characters used as context | 128 |
| `batch_size` | Number of sequences in a training batch | 64 |
| `epochs` | Number of training passes | 5 |
| `n_embd` | Transformer embedding dimension | 128 |
| `n_head` | Number of attention heads | 4 |
| `n_layer` | Number of Transformer blocks | 3 |
| `dropout` | Dropout probability | 0.1 |
| `learning_rate` | AdamW learning rate | 0.0003 |
| `generation_temperature` | Controls randomness in generated text | 0.8 |
| `generation_top_k` | Limits token selection to the top-k candidates | 40 |

The embedding dimension must be divisible by the number of attention heads. For a quick smoke run, use smaller sample counts, a smaller batch size and fewer epochs; keep enough samples to create at least one full training batch and validation batch.

Command-line overrides are also supported:

```bash
python main.py --train-samples 500 --validation-samples 100 --epochs 2
```

## 9. How this implementation improves/maintains performance

The following mechanisms are used in the implementation:

1. **Character-level vocabulary:** avoids downloading or training a separate tokenizer and keeps the vocabulary relatively small. The trade-off is that character-level models generally need more prediction steps than subword-token models.
2. **Causal (look-ahead) mask:** prevents each position from attending to future characters, so the model learns the correct left-to-right next-token prediction task.
3. **Multi-head self-attention:** allows the model to represent different relationships between characters and contexts in parallel attention heads.
4. **Positional embeddings:** give the model information about character order, because self-attention alone does not encode sequence positions.
5. **Residual connections and layer normalization:** support more stable information and gradient flow through stacked Transformer blocks.
6. **GELU feed-forward network:** adds a nonlinear transformation after attention to learn richer representations.
7. **Dropout:** regularizes the network and can reduce overfitting on the selected small training subset.
8. **AdamW optimizer:** uses adaptive parameter updates and decoupled weight decay.
9. **Gradient clipping:** limits unusually large gradient norms and helps stabilize training.
10. **Validation monitoring:** measures generalization on a separate validation split and saves the checkpoint with the lowest validation loss.
11. **Weight tying:** shares the token embedding and language-model output weights, reducing the number of independent trainable parameters.
12. **Streaming and subset loading:** reduces memory and storage requirements compared with loading the entire dataset at once.

These methods do not guarantee high-quality stories. Output quality depends on the selected data subset, model capacity, training time, random seed and hardware. A small character-level model may produce spelling mistakes, repetition or incoherent passages; this is a useful limitation to discuss in the lab report.


=======
The experiment configurations use a limited batch budget. Treat them as exploratory comparisons, not as a complete hyperparameter optimisation study.
>>>>>>> bd23b25 (Update Readme files)
