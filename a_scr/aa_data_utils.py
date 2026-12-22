# aa_data_utils.py

"""
Утилиты для загрузки и обработки датасетов.
"""
import argparse
from pathlib import Path
from huggingface_hub import hf_hub_download
import zstandard as zstd
import json
import os

def download_raw_alpaca(output_dir: Path = None):
    """
    Скачивает сырой датасет ru_turbo_alpaca_evol_instruct с HuggingFace
    и сохраняет его в папку b_data/ba_raw/baa_alpaca/.
    
    Returns:
        Path к сохранённому файлу data.jsonl
    """
    if output_dir is None:
        output_dir = Path(__file__).parent.parent / "b_data" / "ba_raw" / "baa_alpaca"
        
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "data.jsonl"
    
    # Если файл уже существует, не скачиваем повторно
    if output_file.exists():
        print(f"Файл уже существует: {output_file}")
        return output_file
    
    print("Скачиваем сырой датасет alpaca с HuggingFace")
    
    compressed_path = hf_hub_download(
        repo_id="IlyaGusev/ru_turbo_alpaca_evol_instruct",
        filename="data.jsonl.zst",
        repo_type="dataset"
    )
    
    # 2. Распаковываем zstandard и сохраняем в data/raw/alpaca/data.jsonl
    print("Распаковываем файл")
    with open(compressed_path, 'rb') as compressed_file:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(compressed_file) as reader:
            with open(output_file, 'wb') as output:
                output.write(reader.read())
    
    print(f"Сырые данные сохранены в: {output_file}")
    return output_file

def load_alpaca_dataset(data_path: Path = None):
    """
    Загружает датасет alpaca из локального файла или скачивает его.
    """
    from datasets import load_dataset
    
    if data_path is None:
        data_path = Path(__file__).parent.parent / "b_data" / "ba_raw" / "baa_alpaca" / "data.jsonl"
        
    # Если файл не существует, скачиваем его
    if not data_path.exists():
        download_raw_alpaca()
        
    # Загружаем локальный файл
    dataset = load_dataset(
        "json",
        data_files=str(data_path),
        split="train"
    )
        
    return dataset


