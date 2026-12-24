# llm_gpt_fune_tuning_lora_hf

![Status](https://img.shields.io/badge/Status-Work%20in%20progress-yellow?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge)

## Content

- [Roadmap](#roadmap)
- [Project intro](#project-intro)
- [Fast start](#fast-start)
- [Project Architecture](#project-architecture)
- [Project structure](#project-structure)
- [Tech](#tech)

## Roadmap

- [x] Project structure creating
- [ ] Setup: model + tokenizer + special tokens
- [ ] Dataset 1: ru_turbo_alpaca (HuggingFace)
- [ ] Preprocessing + DataCollator
- [ ] Forward pass & loss check
- [ ] Full fine-tuning (TrainingArguments + Trainer)
- [ ] Inference and generation
- [ ] LoRA fine-tuning
- [ ] Push models to HF Hub

## Project intro
This project provides examples of fine-tuning models from the `GPT-2` family (from the Hugging Face platform) on dataset `ru_turbo_alpaca`, demonstrates several methods for preparing these datasets, and includes an example of fine-tuning a model using the `LoRA` method:
- **ru_turbo_alpaca** - instructions and dialogues ([HuggingFace](https://huggingface.co/datasets/IlyaGusev/ru_turbo_alpaca_evol_instruct))


**The purpose of this project** is to demonstrate the general principle behind training LLM models; therefore, it uses a lightweight model `rugpt3small_based_on_gpt2` that is not suitable for serious tasks but can easily run on a CPU.

## Fast start

```bash
# 1. Clone
git clone https://github.com/VVN8819/llm_gpt_fune_tuning_lora_hf.git
cd llm_gpt_fune_tuning_lora_hf

# 2. Create a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1   # Windows PowerShell
# source venv/bin/activate    # Linux/Mac

# 3. Install requirements.txt
pip install -r requirements.txt

# 4. Set up a HuggingFace token
copy .env.example .env
# Edit .env and enter your HF_TOKEN

# 5. Download raw data
python -m src.data_utils --download all

# or just alpaca
python -m src.data_utils --download alpaca
```

## Project Architecture

```mermaid

```

## Project structure
```bash
llm_gpt_fune_tuning_lora_hf/
├── a_scr/                           # Source code
│   ├── aa_data_utils.py                    # Utilities for raw data downloading
│   └── ab_config.py                        # Configuration: paths, constants, parameters
│
├── b_data/                          # Project data
│   └── ba_raw/                        # Raw, original data
│       └── baa_alpaca/                   # Folder for dataset from HF
│           └── data.jsonl                   # Original dataset from HF
│
├── notebooks/                       # Jupyter-notebooks for research
│   └── eda/
│       └── 01_explore_alpaca.ipynb         # Exploratory Data Analysis (EDA) alpaca
│
├── .gitignore
├── .env.example              # HuggingFace token
├── LICENSE
├── README.md
└── requirements.txt
```

## Dataset 1: ru_turbo_alpaca (HuggingFace)
### Dataset Card (https://huggingface.co/datasets/IlyaGusev/ru_turbo_alpaca_evol_instruct/blob/main/README.md)
```bash
dataset_info:
  features:
    - name: instruction
      dtype: string
    - name: output
      dtype: string
    - name: iteration
      dtype: uint32
  splits:
    - name: train
      num_bytes: 105428021
      num_examples: 47793
  download_size: 27572163
  dataset_size: 105428021
license: cc-by-4.0
task_categories:
  - text-generation
language:
  - ru
size_categories:
  - 10K<n<100K
```
We can see that `ru_turbo_alpaca` follows a classic **Instruction-Response structure** and contains approximately 48,000 examples. This allows us to use it to train a model for structured dialogue, rather than just for generating continuous text.

### EDA
- 47793 texts downloaded
- Columns: ['instruction', 'output', 'iteration']
- loading and configuration of the model and tokenizer: The vocabulary size and the embedding size match (50260)


## Tech
- Python 3.10+
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- PEFT
- Accelerate
- BitsAndBytes
- Pandas, NumPy
- Matplotlib, Seaborn

[⬆️ Наверх](#content)


