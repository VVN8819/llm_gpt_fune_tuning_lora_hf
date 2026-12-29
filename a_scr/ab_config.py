# ab_config.py

"""
Конфигурация проекта LLM Fine-Tuning.
Единый источник истины для всех настроек.
"""
from pathlib import Path

# Базовая директория проекта (корень репозитория)
BASE_DIR = Path(__file__).parent.parent

# ПУТИ К ДАННЫМ
DATA_DIR = BASE_DIR / "b_data"
RAW_DATA_PATH = DATA_DIR / "ba_raw"
PROCESSED_DATA_DIR = DATA_DIR / "bc_processed"

# EDA артефакты
EDA_DATA_PATH = DATA_DIR / "bb_eda_data"

# Пути к конкретным датасетам
ALPACA_RAW_DIR = RAW_DATA_PATH / "baa_alpaca"
ALPACA_RAW_FILE = ALPACA_RAW_DIR / "data.jsonl"

# Пути для графиков
PLOTS_PATH = BASE_DIR / "c_assets" / "ca_eda"

def create_directories():
    """Создает все необходимые директории проекта."""
    directories = [
        RAW_DATA_PATH,
        PROCESSED_DATA_DIR,
        EDA_DATA_PATH,
        ALPACA_RAW_DIR,
        PLOTS_PATH,
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"- Создана директория: {directory}")

# ============ НАСТРОЙКИ МОДЕЛИ ============
MODEL_NAME = "ai-forever/rugpt3small_based_on_gpt2"

# ============ СПЕЦТОКЕНЫ ============
SPECIAL_TOKENS = {
    "bos_token": "<bos>",
    "eos_token": "<eos>",
    "pad_token": "<pad>",
    "unk_token": "<unk>",
    "sep_token": "<sep>",
}

# ========= СИСТЕМНЫЙ ПРОМТ ==========
SYSTEM_PROMPT = "Ты - полезный ассистент. Отвечай кратко и по делу."

# ========== ГИПЕРПАРАМЕТРЫ ОБУЧЕНИЯ ========
TRAINING_CONFIG = {
    "max_length": 512, # выбран на основе 95-го перцентиля EDA
    "batch_size": 4, # маленький, т.к. обучаем на CPU
    "learning_rate": 2e-4, 
    "num_epochs": 3,
    "warmup_ratio": 0.1,
    "logging_steps": 50,
    "save_steps": 500,
    "weight_decay": 0.01,
}

# ========= LoRA КОНФИГУРАЦИЯ ===========
LORA_CONFIG = {
    "r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.05,
    "target_modules": ["c_attn"], # для GPT-2
    "bias": "none",
    "task_type": "CAUSAL_LM",
}


