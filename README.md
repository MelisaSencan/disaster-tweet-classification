# Disaster Tweet Classification Using Deep Learning

## Project Overview

This project classifies English disaster-related tweets into ten humanitarian information categories. It compares two neural text classifiers with two BERT fine-tuning methods and includes a web application for exploring individual predictions and completed experiments.

## Key Features

- Four classifiers with a shared label mapping and benchmark protocol
- Held-out test evaluation and stratified five-fold cross-validation
- Interactive prediction, model comparison, dataset overview, and research figures
- Google Colab workflows for training, evaluation, artifact export, and live inference

## Dataset

The study uses [HumAID-all (Humanitarian Aid Tweets)](https://huggingface.co/datasets/QCRI/HumAID-all), introduced by [Alam et al. (2021)](https://doi.org/10.1609/icwsm.v15i1.18116). The original splits contain 76,484 records. The cleaned splits contain 53,527 training, 7,792 validation, and 15,159 test records.

The dataset card metadata lists CC BY-NC-SA 4.0, while its licensing section states CC BY-NC 4.0. Consult the dataset publisher and [QCRI terms of use](https://crisisnlp.qcri.org/terms-of-use.html) before obtaining or redistributing the data. The repository contains aggregate results and plots.

## Data Preprocessing

Tweets are checked for missing values, label conflicts, and duplicates within and across splits. Cleaning preserves hashtags, emoji, negation, and meaningful punctuation. TextCNN and BiLSTM learn the vocabulary from training data. Both BERT variants use the pretrained BERT tokenizer with attention masks.

## Model Architectures

### TextCNN

An embedding layer feeds parallel 1-D convolutions with kernel widths 3, 4, and 5. Masked global max pooling combines the features before dropout and classification. See [Kim (2014)](https://aclanthology.org/D14-1181/).

### BiLSTM

A bidirectional LSTM processes packed sequences. Its final forward and backward states are concatenated before dropout and classification. See [Hochreiter and Schmidhuber (1997)](https://doi.org/10.1162/neco.1997.9.8.1735).

### BERT Full Fine-Tuning

All parameters of pretrained BERT Base Uncased and its ten-class prediction head are trainable. See [Devlin et al. (2019)](https://aclanthology.org/N19-1423/).

### BERT LoRA

Rank-eight adapters update the attention query and value projections while the pretrained backbone stays frozen. The classification head is trained with the adapters. See [Hu et al. (2022)](https://openreview.net/forum?id=nZeVKeeFYf9).

## Training Methodology

Weighted cross-entropy uses class weights computed on the training partition. Validation Macro F1 controls early stopping and checkpoint selection. Macro F1 gives each class equal weight and reduces the influence of majority classes on the primary comparison. The held-out test split is used for final evaluation.

## Experimental Results

Final held-out test scores from [benchmark.csv](results/benchmarks/holdout_01/benchmark.csv) and [benchmark.json](results/benchmarks/holdout_01/benchmark.json). Precision, recall, and F1 in the macro columns are averaged equally over classes. ROC-AUC uses one-vs-rest probabilities.

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Macro ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TextCNN | 0.7148 | 0.6737 | 0.7130 | 0.6857 | 0.7151 | 0.9483 |
| BiLSTM | 0.6996 | 0.6722 | 0.7276 | 0.6886 | 0.7041 | 0.9497 |
| BERT Full Fine-Tuning | 0.7708 | 0.7462 | 0.7748 | 0.7566 | 0.7700 | 0.9670 |
| BERT LoRA | 0.7596 | 0.7241 | 0.7809 | 0.7446 | 0.7547 | 0.9653 |

BERT LoRA trains 302,602 parameters, versus 109,489,930 for BERT Full Fine-Tuning, a reduction of 99.72%. Its test Macro F1 is 1.20 percentage points lower. See [per-class results](results/benchmarks/holdout_01/per_class.csv), [holdout figures](results/benchmarks/holdout_01/figures/), and the separate [latency measurements](results/benchmarks/holdout_01/latency.json).

## 5-Fold Cross-Validation

All four models share the same stratified outer folds of the cleaned training split. Each fold trains a fresh model and derives its vocabulary and class weights from its internal training subset. Internal validation selects checkpoints. The original validation and test splits stay outside cross-validation.

Scores are means ± sample standard deviations over five folds per model. See the [20 fold records](results/cross_validation/experiments/cv_full_01/report/folds.csv), [summary CSV](results/cross_validation/experiments/cv_full_01/report/summary.csv), and [summary JSON](results/cross_validation/experiments/cv_full_01/report/summary.json).

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TextCNN | 0.6833 ± 0.0193 | 0.6662 ± 0.0106 | 0.6859 ± 0.0058 | 0.6686 ± 0.0072 | 0.6885 ± 0.0165 |
| BiLSTM | 0.7081 ± 0.0079 | 0.6833 ± 0.0053 | 0.7104 ± 0.0180 | 0.6931 ± 0.0071 | 0.7093 ± 0.0045 |
| BERT Full Fine-Tuning | 0.7665 ± 0.0030 | 0.7404 ± 0.0080 | 0.7662 ± 0.0120 | 0.7503 ± 0.0061 | 0.7646 ± 0.0023 |
| BERT LoRA | 0.7535 ± 0.0052 | 0.7158 ± 0.0068 | 0.7695 ± 0.0169 | 0.7352 ± 0.0079 | 0.7482 ± 0.0045 |

## Web Application

The React frontend and FastAPI backend provide single-tweet classification, four-model comparison, and interactive views of the published results. With checkpoints installed, prediction displays the top category, class probabilities, and request latency. Model confidence is an uncalibrated probability.

## Application Screenshots

![Tweet classification with an illustrative English input](docs/images/web_application_analysis.png)

![Performance page showing the holdout benchmark](docs/images/web_application_performance.png)

## Technologies Used

Python, PyTorch, Hugging Face Transformers and Datasets, PEFT, scikit-learn, FastAPI, React, TypeScript, Vite, and Recharts.

## Project Structure

| Path | Contents |
| --- | --- |
| [src/](src/) | Data loading, preprocessing, models, training, evaluation, and inference |
| [configs/](configs/) | Shared experiment configuration |
| [backend/](backend/) and [frontend/](frontend/) | API, web interface, and published figure downloads |
| [results/](results/) | Reviewed aggregate metrics, histories, and research figures |
| [notebooks/](notebooks/) | Interactive workflows and Colab notebooks |
| [docs/](docs/), [scripts/](scripts/), and [tests/](tests/) | Technical guides, launch scripts, and Python tests |

## Installation and Usage

From the project root, use Python 3.12 and Node.js 22.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r backend/requirements.txt
npm --prefix frontend ci
```

Start the API and frontend from the project root in separate terminals.

```sh
sh scripts/run-api.sh
```

```sh
sh scripts/run-web.sh
```

Open [the frontend](http://127.0.0.1:5173). The API listens on port 8000. The aggregate results, figures, and navigation are available without checkpoint files. Live predictions require the corresponding model checkpoints. Some dataset views and dataset-dependent workflows require local data.

If you have permission to use HumAID-all, the configured loader retrieves the dataset revision pinned in [config.yaml](configs/config.yaml) and stores it locally under `data/humaid/`.

```sh
.venv/bin/python -m src.data_loader
```

## Model Checkpoint Setup

Obtain the trained files from the project authors through an authorized handoff or recover them from your own final Colab export. The [export notebook](notebooks/colab/07_export_results.ipynb) documents the expected layout. A public checkpoint download is currently unavailable.

| Model | Expected checkpoint |
| --- | --- |
| TextCNN | `checkpoints/experiments/textcnn/textcnn_full_01/best.pt` |
| BiLSTM | `checkpoints/experiments/bilstm/bilstm_full_01/best.pt` |
| BERT Full Fine-Tuning | `checkpoints/experiments/bert_full/bert_full_full_01/best.pt` |
| BERT LoRA | `checkpoints/experiments/bert_lora/bert_lora_full_01/best.pt` |

For both BERT runs, copy the matching exported `tokenizer/` directory alongside `best.pt`. BERT LoRA also needs the base model, pinned to the revision in the project configuration. Populate the cache before starting the API.

```sh
export HF_HOME="$PWD/data/huggingface"
.venv/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("bert-base-uncased", revision="86b5e0934494bd15c9632b12f734a8a67f723594", allow_patterns=["config.json", "model.safetensors"])'
```

Use checkpoint files from a trusted source. The exported checkpoints preserve the original label order and preprocessing assets.

## Google Colab Notebooks

- [Setup](notebooks/colab/00_colab_setup.ipynb)
- Training for [TextCNN](notebooks/colab/01_train_textcnn.ipynb), [BiLSTM](notebooks/colab/02_train_bilstm.ipynb), [BERT Full Fine-Tuning](notebooks/colab/03_train_bert_full.ipynb), and [BERT LoRA](notebooks/colab/04_train_bert_lora.ipynb)
- [Cross-validation](notebooks/colab/05_cross_validation.ipynb), [final evaluation](notebooks/colab/06_final_evaluation.ipynb), and [export](notebooks/colab/07_export_results.ipynb)
- [Live demo](notebooks/colab/08_live_demo.ipynb)

Upload a copy of the source to your Drive and set the project path in Colab. The live demo requires the exported checkpoints and saved aggregate results.

## Limitations

The evaluation covers English HumAID tweets and the study's predefined categories. Generalization to new events and platforms remains uncertain. Rare classes have fewer examples, and model confidence is uncalibrated. Latency depends on hardware, batch size, precision, and warm-up. This software is a research demonstration.

## Authors

Melisa Şencan and Bade Kaya
