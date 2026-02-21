"""
Конфигурация для Telegram бота с OpenAI
"""

import os
from dotenv import load_dotenv

# Загрузка переменных окружения
load_dotenv()

# Telegram Bot Token
BOT_TOKEN = os.getenv('BOT_TOKEN')
if not BOT_TOKEN:
    raise ValueError("BOT_TOKEN не найден в .env файле!")

# OpenAI API Configuration
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY не найден в .env файле!")

# OpenAI модель (по умолчанию gpt-4o-mini - стабильная и быстрая)
OPENAI_MODEL = os.getenv('OPENAI_MODEL', 'gpt-4o-mini')

# Прокси настройки (опционально)
HTTPS_PROXY = os.getenv('HTTPS_PROXY')
HTTP_PROXY = os.getenv('HTTP_PROXY')

# Настройки контекста
MAX_CONTEXT_MESSAGES = int(os.getenv('MAX_CONTEXT_MESSAGES', '10'))  # Максимум сообщений в контексте
SYSTEM_MESSAGE = os.getenv('SYSTEM_MESSAGE', 'Ты полезный AI-ассистент. Отвечай кратко и по делу.')

# Настройки OpenAI
# Температура по умолчанию (для gpt-4o-mini можно 0.0-2.0, для gpt-5-mini только 1.0)
OPENAI_TEMPERATURE = float(os.getenv('OPENAI_TEMPERATURE', '0.7'))
OPENAI_MAX_TOKENS = int(os.getenv('OPENAI_MAX_TOKENS', '1000'))

# Настройки логирования
LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')

# Команды для очистки контекста
CLEAR_CONTEXT_COMMANDS = ['очистить контекст', 'clear context', '/clear', 'очистить', 'clear']
