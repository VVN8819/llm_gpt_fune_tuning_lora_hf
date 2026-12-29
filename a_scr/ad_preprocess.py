# ad_preprocess.py

"""
Утилиты для препроцессинга датасетов.
Формирует input_ids, attention_mask и labels для обучения модели.
"""
import torch
from transformers import PreTrainedTokenizer
from .ab_config import SYSTEM_PROMPT, TRAINING_CONFIG

def preprocess_alpaca_example(
    example: dict,
    tokenizer: PreTrainedTokenizer,
    max_length: int = None,
    system_prompt: str = None
) -> dict:
    """
    Препроцессинг одного примера из датасета alpaca.
    
    Формирует структуру:
    <bos>Системный промт<sep>Инструкция<sep>Ответ<eos>
    
    Labels заполняются -100 для системного промта и инструкции,
    чтобы модель училась генерировать только ответ.
    
    Args:
        example: словарь с ключами 'instruction' и 'output'
        tokenizer: инициализированный токенайзер
        max_length: максимальная длина последовательности (если None, берётся из конфига)
        system_prompt: системный промт (если None, берётся из конфига)
    
    Returns:
        словарь с ключами 'input_ids', 'attention_mask', 'labels'
    """
    if max_length is None:
        max_length = TRAINING_CONFIG["max_length"]
        
    if system_prompt is None:
        system_prompt = SYSTEM_PROMPT
        
    # Извлекаем инструкцию и ответ
    instruction = example["instruction"]
    output = example["output"]
    
    # Формируем системную часть (до второго <sep>)
    system_part = f"{tokenizer.bos_token}{system_prompt}{tokenizer.sep_token}{instruction}{tokenizer.sep_token}"
    
    # Формируем полный промт
    full_prompt = f"{system_part}{output}{tokenizer.eos_token}"
    
    # Токенизируем полный промт
    tokenized = tokenizer(
        full_prompt,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors=None, # возвращаем списки, а не тензоры
    )
    
    input_ids = tokenized["input_ids"]
    attention_mask = tokenized["attention_mask"]
    
    # Создаём labels: копируем input_ids
    labels = input_ids.copy()
    
    # Считаем длину системной части в токенах
    system_part_ids = tokenizer.encode(system_part, add_special_tokens=False)
    system_length = len(system_part_ids)
    
    # Заполняем -100 для системного промта и инструкции
    # (всё до конца system_part включительно)
    for i in range(min(system_length, len(labels))):
        labels[i] = -100
        
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }

def preprocess_dataset(
    dataset,
    tokenizer: PreTrainedTokenizer,
    max_length: int = None,
    system_prompt: str = None,
    num_examples: int = None,
) -> list:
    """
    Препроцессинг всего датасета.
    
    Args:
        dataset: HuggingFace Dataset или список словарей
        tokenizer: инициализированный токенайзер
        max_length: максимальная длина последовательности
        system_prompt: системный промт
        num_examples: количество примеров для обработки (для тестирования)
    
    Returns:
        список словарей с input_ids, attention_mask, labels
    """
    if num_examples is not None:
        dataset = dataset.select(range(num_examples))
        
    processed = []
    for example in dataset:
        processed_example = preprocess_alpaca_example(
            example, tokenizer, max_length, system_prompt
        )
        processed.append(processed_example)
        
    return processed


