# ab_config.py

"""
Конфигурация проекта LLM Fine-Tuning.
Единый источник истины для всех настроек.
"""
from pathlib import Path
import os
from dotenv import load_dotenv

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
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"- Создана директория: {directory}")


