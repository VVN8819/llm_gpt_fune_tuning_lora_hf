# a_scr/ac_model_utils.py

"""
Утилиты для загрузки и настройки модели и токенайзера.
"""
from transformers import AutoTokenizer, AutoModelForCausalLM
from .ab_config import MODEL_NAME, SPECIAL_TOKENS

def load_model_and_tokenizer(model_name: str = MODEL_NAME):
    """
    Загружает базовую модель и токенайзер с HuggingFace.
    """
    print(f"Загружаем модель и токенайзер: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    
    return model, tokenizer

def setup_special_tokens(tokenizer, model, special_tokens: dict = SPECIAL_TOKENS):
    """
    Добавляет специальные токены в токенайзер и подгоняет размер слоя эмбеддингов модели.
    """
    print(f"Добавляем спецтокены: {len(special_tokens.keys())}")
    
    # Добавляем токены в словарь
    tokenizer.add_special_tokens(special_tokens)
    
    # Подгоняем размер матрицы эмбеддингов модели под новый размер словаря
    model.resize_token_embeddings(len(tokenizer))
    
    return model, tokenizer




