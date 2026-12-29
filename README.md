# llm_gpt_fune_tuning_lora_hf

![Status](https://img.shields.io/badge/Status-Work%20in%20progress-yellow?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge)

## Content

- [Roadmap](#roadmap)
- [Project intro](#project-intro)
- [Fast start](#fast-start)
- [Project Architecture](#project-architecture)
- [Project structure](#project-structure)
- [Setup: model, tokenizer, special tokens](#setup-model-tokenizer-special-tokens)
- [Dataset 1: ru_turbo_alpaca (HuggingFace)](#dataset-1-ru_turbo_alpaca-huggingface)
- [Tech](#tech)

## Roadmap

- [x] Project structure creating
- [x] Setup: model + tokenizer + special tokens
- [x] Dataset 1: ru_turbo_alpaca (HuggingFace)
- [x] EDA of ru_turbo_alpaca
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
│   ├── ab_config.py                        # Configuration: paths, constants, parameters
│   ├── ac_model_utils.py                   # Loading and configuring the model and tokenizer
│   └── ad_preprocess.py                    # Dataset preprocessing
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

## Setup: model, tokenizer, special tokens
```bash
from a_scr.ac_model_utils import load_model_and_tokenizer, setup_special_tokens

# 1. Loading the base model and tokenizer
model, tokenizer = load_model_and_tokenizer()

# 2. Add special tokens and adjust the embedding size
model, tokenizer = setup_special_tokens(tokenizer, model)
```
- Tokenizer vocabulary size: 50260
- Model embedding size: 50260

## Dataset 1: ru_turbo_alpaca (HuggingFace)
### Dataset Card
https://huggingface.co/datasets/IlyaGusev/ru_turbo_alpaca_evol_instruct/blob/main/README.md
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

#### Analysis of lengths in tokens
Many engineers choose a `max_length` of 512 or 1024 quite arbitrarily. The right engineering approach is to look at **the 95th percentile** of the token length distribution. 

**This strikes a balance:** you only truncate the longest, rarest outliers (5% of the data), while saving up to 50% of your VRAM and training time.

![Instruction and Output's lengths in tokens](c_assets/ca_eda/dl_text_lengths_alpaca.png)
- 95% of instructions contain up to 210 tokens.
- 95% of responses contain up to 492 tokens.

**Statistics**
```bash
      instr_len_tokens	output_len_tokens
count	47793.000000	    47793.000000
mean	69.717804	        215.868642
std 	81.524556        	172.395148
min  	5.000000	        1.000000
50% 	45.000000       	202.000000
90% 	142.000000      	409.000000
95%  	210.000000      	492.000000
99% 	409.000000      	739.000000
max  	2449.000000     	3767.000000
```

**The warning**
```bash
[transformers] Token indices sequence length is longer than the specified maximum sequence length for this model (2449 > 2048). Running this sequence through the model will result in indexing errors
```
We intentionally perform tokenization without truncation so that we can observe the actual distribution. However, when feeding the data into the model, we will certainly enable `truncation=True` to trim any outliers down to `max_length`.

**Conclusion:**
- `max_length=512` will cover 92–93% of the full sequences, while truncating ~7–8% of the longer examples. Advantage: fast on a CPU.
- `max_length=768` will cover 96–97%. This offers a compromise between coverage and speed.
- `max_length=1024` (the model's maximum) will cover 98–99%, but it is slower on a CPU (training could take hours).

We chose `max_length=512` based on our EDA: the median length of a full sequence (instruction + outputs) is 272 tokens, and 512 covers over 92% of the data. This represents a reasonable trade-off between the completeness of the training set and training speed on a CPU. For production, we would increase the limit to 768–1024.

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


