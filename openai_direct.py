"""
Скрипт для работы с OpenAI API с использованием заготовленных промптов
Загружает настройки промптов из prompts.json и позволяет выбрать нужный
"""

import os
import json
import argparse
from openai import OpenAI
from dotenv import load_dotenv
import httpx
from datetime import datetime

# Загрузка переменных окружения из .env файла
load_dotenv()

# Получение модели из переменной окружения (по умолчанию gpt-4o-mini)
OPENAI_MODEL = os.getenv('OPENAI_MODEL', 'gpt-4o-mini')


def load_prompts(json_file='prompts.json'):
    """
    Загрузка промптов из JSON файла
    
    Args:
        json_file: путь к JSON файлу с промптами
        
    Returns:
        Список промптов
    """
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return data.get('prompts', [])
    except FileNotFoundError:
        print(f"Ошибка: файл {json_file} не найден!")
        return []
    except json.JSONDecodeError as e:
        print(f"Ошибка при чтении JSON файла: {e}")
        return []


def display_prompts(prompts):
    """
    Отображение списка доступных промптов
    
    Args:
        prompts: список промптов
    """
    print("\n" + "="*80)
    print("ДОСТУПНЫЕ ПРОМПТЫ:")
    print("="*80)
    
    for prompt in prompts:
        print(f"\n[{prompt['id']}] {prompt['name']}")
        print(f"    Роль: {prompt['role']}")
        print(f"    Контекст: {prompt['context']}")
    
    print("="*80)


def get_prompt_by_id(prompts, prompt_id):
    """
    Получить промпт по ID
    
    Args:
        prompts: список промптов
        prompt_id: ID промпта
        
    Returns:
        Промпт или None если не найден
    """
    for prompt in prompts:
        if prompt['id'] == prompt_id:
            return prompt
    return None


def build_system_message(prompt, require_json=True):
    """
    Построение системного сообщения на основе промпта
    
    Args:
        prompt: объект промпта из JSON
        require_json: требовать ли JSON формат ответа (по умолчанию True)
        
    Returns:
        Системное сообщение
    """
    # Системное сообщение с ролью
    system_content = prompt['role']
    
    # Добавляем контекст к системному сообщению
    if prompt.get('context'):
        system_content += f"\n\nКонтекст: {prompt['context']}"
    
    # Добавляем формат ответа
    if prompt.get('format'):
        system_content += f"\n\nФормат ответа: {prompt['format']}"
    
    # Обязательное требование к формату JSON (если включено)
    if require_json:
        system_content += '\n\n' + '='*60
        system_content += '\n⚠️ КРИТИЧЕСКИ ВАЖНО - ОБЯЗАТЕЛЬНЫЙ ФОРМАТ ВЫВОДА ⚠️'
        system_content += '\n' + '='*60
        system_content += '\n\nТы ОБЯЗАН вернуть ответ ИСКЛЮЧИТЕЛЬНО в виде ВАЛИДНОГО JSON.'
        system_content += '\nНикакого дополнительного текста, никаких пояснений вне JSON!'
        system_content += '\n\nТОЧНЫЙ ФОРМАТ:'
        system_content += '\n```json'
        system_content += '\n{'
        system_content += '\n  "title": "краткое название/заголовок ответа",'
        system_content += '\n  "steps": ["шаг 1", "шаг 2", "шаг 3"],'
        system_content += '\n  "notes": ["примечание 1", "примечание 2"]'
        system_content += '\n}'
        system_content += '\n```'
        system_content += '\n\nОПИСАНИЕ ПОЛЕЙ:'
        system_content += '\n• "title" (string, обязательно) - краткое название или заголовок твоего ответа'
        system_content += '\n• "steps" (array, обязательно) - массив строк с пошаговыми инструкциями или основными пунктами ответа'
        system_content += '\n• "notes" (array, обязательно) - массив строк с дополнительными примечаниями, рекомендациями или важной информацией'
        system_content += '\n\n🚨 ПРАВИЛА:'
        system_content += '\n1. Возвращай ТОЛЬКО JSON объект, без текста до или после'
        system_content += '\n2. Все три поля обязательны: title, steps, notes'
        system_content += '\n3. steps и notes должны быть массивами строк'
        system_content += '\n4. Используй корректные кавычки и запятые'
        system_content += '\n5. Весь текст должен быть валидным JSON согласно RFC 8259'
        system_content += '\n' + '='*60
    
    return system_content


def build_initial_messages(prompt, user_input, require_json=True):
    """
    Построение начальных сообщений для OpenAI API на основе промпта
    
    Args:
        prompt: объект промпта из JSON
        user_input: пользовательский ввод
        require_json: требовать ли JSON формат ответа (по умолчанию True)
        
    Returns:
        Список сообщений для API
    """
    messages = []
    
    # Системное сообщение
    messages.append({"role": "system", "content": build_system_message(prompt, require_json)})
    
    # Пользовательское сообщение
    user_content = prompt['question']
    
    # Добавляем пользовательский ввод
    if user_input:
        user_content += f"\n\nДанные для обработки:\n{user_input}"
    
    messages.append({"role": "user", "content": user_content})
    
    return messages


def validate_json_response(response_text):
    """
    Валидация JSON ответа от модели
    
    Args:
        response_text: текст ответа от модели
        
    Returns:
        Tuple (parsed_json, is_valid, error_message)
    """
    try:
        # Попытка найти JSON в ответе (на случай если модель добавила текст)
        start_idx = response_text.find('{')
        end_idx = response_text.rfind('}')
        
        if start_idx == -1 or end_idx == -1:
            return None, False, "JSON объект не найден в ответе"
        
        json_text = response_text[start_idx:end_idx+1]
        parsed = json.loads(json_text)
        
        # Проверка наличия обязательных полей
        required_fields = ['title', 'steps', 'notes']
        missing_fields = [field for field in required_fields if field not in parsed]
        
        if missing_fields:
            return parsed, False, f"Отсутствуют обязательные поля: {', '.join(missing_fields)}"
        
        # Проверка типов полей
        if not isinstance(parsed['title'], str):
            return parsed, False, "Поле 'title' должно быть строкой"
        
        if not isinstance(parsed['steps'], list):
            return parsed, False, "Поле 'steps' должно быть массивом"
        
        if not isinstance(parsed['notes'], list):
            return parsed, False, "Поле 'notes' должно быть массивом"
        
        return parsed, True, None
        
    except json.JSONDecodeError as e:
        return None, False, f"Ошибка парсинга JSON: {e}"
    except Exception as e:
        return None, False, f"Неожиданная ошибка: {e}"


def save_json_to_file(json_data, prompt_id, output_dir='output'):
    """
    Сохранение JSON ответа в файл
    
    Args:
        json_data: распарсенный JSON объект для сохранения
        prompt_id: ID промпта
        output_dir: директория для сохранения файлов (по умолчанию 'output')
        
    Returns:
        Путь к сохраненному файлу или None при ошибке
    """
    try:
        # Создаем директорию если её нет
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # Формируем имя файла: prompt_{id}_{YYYY-MM-DD}_{HH-MM-SS}.json
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"prompt_{prompt_id}_{timestamp}.json"
        filepath = os.path.join(output_dir, filename)
        
        # Сохраняем JSON в файл
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)
        
        return filepath
        
    except Exception as e:
        print(f"\n⚠️ Ошибка при сохранении файла: {e}")
        return None


def format_json_output(json_data):
    """
    Форматированный вывод JSON данных
    
    Args:
        json_data: распарсенный JSON объект
        
    Returns:
        Отформатированная строка для вывода
    """
    output = []
    output.append("="*80)
    output.append("📋 СТРУКТУРИРОВАННЫЙ ОТВЕТ (JSON)")
    output.append("="*80)
    output.append(f"\n📌 Заголовок: {json_data['title']}")
    
    output.append(f"\n📝 Шаги ({len(json_data['steps'])}):")
    for i, step in enumerate(json_data['steps'], 1):
        output.append(f"   {i}. {step}")
    
    output.append(f"\n💡 Примечания ({len(json_data['notes'])}):")
    for i, note in enumerate(json_data['notes'], 1):
        output.append(f"   • {note}")
    
    output.append("\n" + "="*80)
    output.append("📄 RAW JSON:")
    output.append("="*80)
    output.append(json.dumps(json_data, ensure_ascii=False, indent=2))
    output.append("="*80)
    
    return "\n".join(output)


def send_message(client, messages, temperature, max_tokens, require_json=True):
    """
    Отправка сообщения в OpenAI API
    
    Args:
        client: OpenAI клиент
        messages: история сообщений
        temperature: температура генерации
        max_tokens: максимальное количество токенов
        require_json: требовать ли JSON формат через response_format (по умолчанию True)
        
    Returns:
        Tuple (ответ, объект с информацией) или (None, None) при ошибке
    """
    try:
        request_params = {
            "model": OPENAI_MODEL,
            "messages": messages,
            "max_completion_tokens": max_tokens
        }
        
        # Добавляем температуру только если она не равна 1 (для совместимости)
        if temperature != 1.0:
            request_params["temperature"] = temperature
        
        # Принудительный JSON режим через response_format
        if require_json:
            request_params["response_format"] = {"type": "json_object"}
        
        response = client.chat.completions.create(**request_params)
        
        answer = response.choices[0].message.content
        
        # Создаем объект с информацией о запросе
        info = {
            'total_tokens': response.usage.total_tokens,
            'prompt_tokens': response.usage.prompt_tokens,
            'completion_tokens': response.usage.completion_tokens,
            'finish_reason': response.choices[0].finish_reason
        }
        
        return answer, info
        
    except Exception as e:
        print(f"\n❌ Ошибка при выполнении запроса: {e}")
        return None, None


def main():
    """Основная функция для выполнения запроса к OpenAI"""
    
    # Настройка парсера аргументов командной строки
    parser = argparse.ArgumentParser(
        description='Скрипт для работы с OpenAI API с использованием заготовленных промптов'
    )
    
    parser.add_argument(
        '--prompt-id',
        type=int,
        help='ID промпта из prompts.json (если не указан, будет запрошен интерактивно)'
    )
    
    parser.add_argument(
        '--temperature',
        type=float,
        default=0.7,
        help='Температура генерации (0.0 - 1.0). По умолчанию: 0.7'
    )
    
    parser.add_argument(
        '--max_tokens',
        type=int,
        default=2000,
        help='Максимальное количество токенов в ответе. По умолчанию: 2000'
    )
    
    parser.add_argument(
        '--input',
        type=str,
        help='Входные данные для промпта (если не указано, будет использован test_input или запрошен интерактивно)'
    )
    
    parser.add_argument(
        '--use-test-input',
        action='store_true',
        help='Использовать test_input из промпта вместо запроса у пользователя'
    )
    
    parser.add_argument(
        '--api_key',
        type=str,
        help='API ключ OpenAI (если не указан, берется из переменной окружения OPENAI_API_KEY)'
    )
    
    parser.add_argument(
        '--proxy',
        type=str,
        help='Прокси сервер (например: http://localhost:8080). Если не указан, берется из HTTPS_PROXY'
    )
    
    parser.add_argument(
        '--prompts-file',
        type=str,
        default='prompts.json',
        help='Путь к файлу с промптами. По умолчанию: prompts.json'
    )
    
    parser.add_argument(
        '--require-json',
        action='store_true',
        default=True,
        help='Требовать JSON формат ответа (по умолчанию: включено)'
    )
    
    parser.add_argument(
        '--no-json',
        action='store_true',
        help='Отключить требование JSON формата ответа'
    )
    
    parser.add_argument(
        '--save-json',
        action='store_true',
        default=True,
        help='Сохранять JSON ответы в файлы (по умолчанию: включено)'
    )
    
    parser.add_argument(
        '--no-save',
        action='store_true',
        help='Не сохранять JSON ответы в файлы'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='output',
        help='Директория для сохранения JSON файлов (по умолчанию: output)'
    )
    
    args = parser.parse_args()
    
    # Обработка флагов JSON
    if args.no_json:
        args.require_json = False
    
    # Обработка флагов сохранения
    if args.no_save:
        args.save_json = False
    
    # Загрузка промптов
    prompts = load_prompts(args.prompts_file)
    if not prompts:
        print("Не удалось загрузить промпты. Проверьте файл prompts.json")
        return
    
    # Получение ID промпта
    prompt_id = args.prompt_id
    if not prompt_id:
        display_prompts(prompts)
        while True:
            try:
                prompt_input = input("\nВведите номер промпта: ").strip()
                if not prompt_input:
                    print("Ошибка: номер промпта не может быть пустым!")
                    continue
                prompt_id = int(prompt_input)
                break
            except ValueError:
                print("Ошибка: введите корректный номер промпта!")
            except EOFError:
                print("\nОтменено пользователем")
                return
    
    # Получение выбранного промпта
    selected_prompt = get_prompt_by_id(prompts, prompt_id)
    if not selected_prompt:
        print(f"Ошибка: промпт с ID {prompt_id} не найден!")
        display_prompts(prompts)
        return
    
    # Получение входных данных
    user_input = args.input
    if not user_input:
        if args.use_test_input:
            user_input = selected_prompt.get('test_input', '')
            print(f"\nИспользуется тестовый ввод: {user_input[:100]}...")
        else:
            print(f"\nВыбран промпт: {selected_prompt['name']}")
            print(f"Описание: {selected_prompt['context']}")
            
            if selected_prompt.get('test_input'):
                print(f"\nТестовый пример:")
                print(f"{selected_prompt['test_input'][:200]}...")
                print("\n(Вы можете использовать этот пример или ввести свои данные)")
            
            try:
                print("\nВведите данные для обработки (или нажмите Enter для использования test_input):")
                user_input = input().strip()
                
                if not user_input:
                    user_input = selected_prompt.get('test_input', '')
                    if user_input:
                        print("Используется test_input из промпта")
            except EOFError:
                user_input = selected_prompt.get('test_input', '')
    
    # Получение температуры (интерактивно, если нужно)
    temperature = args.temperature
    if args.temperature == 0.7 and not any(arg.startswith('--temperature') for arg in os.sys.argv):
        # Если температура не была явно указана в аргументах, спросим пользователя
        try:
            temp_input = input(f"\nВведите температуру (0.0 - 1.0) [{temperature}]: ").strip()
            if temp_input:
                try:
                    temperature = float(temp_input)
                    if not (0.0 <= temperature <= 1.0):
                        print("Температура должна быть в диапазоне от 0.0 до 1.0. Используется значение по умолчанию.")
                        temperature = 0.7
                except ValueError:
                    print("Неверный формат. Используется значение по умолчанию.")
                    temperature = 0.7
        except EOFError:
            pass
    
    # Получение API ключа
    api_key = args.api_key or os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("\nОшибка: API ключ не найден!")
        print("Укажите API ключ через аргумент --api_key или установите переменную окружения OPENAI_API_KEY")
        return
    
    # Получение прокси
    proxy = args.proxy or os.getenv('HTTPS_PROXY') or os.getenv('HTTP_PROXY')
    
    # Инициализация клиента OpenAI
    try:
        if proxy:
            print(f"\nИспользуется прокси: {proxy}")
            http_client = httpx.Client(
                proxy=proxy,
                timeout=60.0
            )
            client = OpenAI(api_key=api_key, http_client=http_client)
        else:
            client = OpenAI(api_key=api_key, timeout=60.0)
    except Exception as e:
        print(f"Ошибка при инициализации клиента OpenAI: {e}")
        return
    
    # Построение начальных сообщений
    messages = build_initial_messages(selected_prompt, user_input, args.require_json)
    
    # Вывод параметров сессии
    print("\n" + "="*80)
    print("ПАРАМЕТРЫ ДИАЛОГОВОЙ СЕССИИ:")
    print("="*80)
    print(f"Промпт: [{selected_prompt['id']}] {selected_prompt['name']}")
    print(f"Роль: {selected_prompt['role'][:60]}...")
    print(f"Модель: {OPENAI_MODEL}")
    print(f"Температура: {temperature}")
    print(f"Максимум токенов: {args.max_tokens}")
    if args.require_json:
        print(f"Режим JSON: ✅ ПРИНУДИТЕЛЬНО ВКЛЮЧЕН (response_format: json_object)")
        print(f"  └─ Формат: {{ \"title\": \"...\", \"steps\": [...], \"notes\": [...] }}")
    else:
        print(f"Режим JSON: ❌ Отключен")
    if args.require_json and args.save_json:
        print(f"Сохранение JSON: ✅ Включено (директория: {args.output_dir})")
    else:
        print(f"Сохранение JSON: ❌ Отключено")
    print("="*80)
    print("\n💡 Подсказка: Введите 'exit', 'quit' или 'выход' для завершения диалога\n")
    
    # Счетчик сообщений и токенов
    message_count = 0
    total_tokens_used = 0
    
    # Диалоговый цикл
    while True:
        message_count += 1
        
        # Вывод номера сообщения
        if message_count == 1:
            print(f"{'─'*80}")
            print(f"📨 Сообщение #{message_count} (начальный запрос)")
            print(f"{'─'*80}")
            print(f"Вопрос: {user_input[:200]}..." if len(user_input) > 200 else f"Вопрос: {user_input}")
        else:
            print(f"\n{'─'*80}")
            print(f"📨 Сообщение #{message_count}")
            print(f"{'─'*80}")
        
        print("\n⏳ Отправка запроса к OpenAI API...\n")
        
        # Отправка запроса
        answer, info = send_message(client, messages, temperature, args.max_tokens, args.require_json)
        
        if answer is None:
            print("\n⚠️  Не удалось получить ответ. Попробуйте снова или введите 'exit' для выхода.")
            continue
        
        # Добавляем ответ ассистента в историю
        messages.append({"role": "assistant", "content": answer})
        
        # Вывод ответа с учетом режима JSON
        if args.require_json:
            # Валидация и вывод JSON ответа
            json_data, is_valid, error_msg = validate_json_response(answer)
            
            if is_valid:
                print(format_json_output(json_data))
                
                # Сохранение JSON в файл
                if args.save_json:
                    saved_path = save_json_to_file(json_data, selected_prompt['id'], args.output_dir)
                    if saved_path:
                        print(f"\n💾 JSON сохранен в файл: {saved_path}")
            else:
                print("="*80)
                print("⚠️ ОТВЕТ НЕ СООТВЕТСТВУЕТ ФОРМАТУ JSON")
                print("="*80)
                print(f"Ошибка: {error_msg}")
                print("\n🤖 RAW ОТВЕТ ОТ МОДЕЛИ:")
                print("="*80)
                print(answer)
                print("="*80)
        else:
            # Обычный вывод без проверки JSON
            print("="*80)
            print("🤖 ОТВЕТ ОТ МОДЕЛИ:")
            print("="*80)
            print(answer)
            print("="*80)
        
        # Вывод статистики
        total_tokens_used += info['total_tokens']
        print(f"\n📊 Статистика:")
        print(f"  • Токены (это сообщение): {info['total_tokens']} (запрос: {info['prompt_tokens']}, ответ: {info['completion_tokens']})")
        print(f"  • Всего токенов за сессию: {total_tokens_used}")
        print(f"  • Сообщений в истории: {len(messages)}")
        print(f"  • Причина завершения: {info['finish_reason']}")
        
        # Запрос следующего вопроса
        print(f"\n{'─'*80}")
        print("💬 Продолжите диалог или введите команду выхода")
        print(f"{'─'*80}")
        
        try:
            next_question = input("\nВаш вопрос: ").strip()
            
            # Проверка команд выхода
            if next_question.lower() in ['exit', 'quit', 'выход', 'q', 'bye']:
                print("\n" + "="*80)
                print("👋 ЗАВЕРШЕНИЕ ДИАЛОГОВОЙ СЕССИИ")
                print("="*80)
                print(f"📈 Итоговая статистика:")
                print(f"  • Всего сообщений: {message_count}")
                print(f"  • Всего токенов использовано: {total_tokens_used}")
                print(f"  • История содержит: {len(messages)} сообщений")
                print("="*80)
                print("\nСпасибо за использование! До свидания! 👋\n")
                break
            
            # Проверка на пустой ввод
            if not next_question:
                print("\n⚠️  Вопрос не может быть пустым. Попробуйте снова или введите 'exit' для выхода.")
                continue
            
            # Добавляем новый вопрос пользователя в историю
            messages.append({"role": "user", "content": next_question})
            
        except (EOFError, KeyboardInterrupt):
            print("\n\n" + "="*80)
            print("👋 ДИАЛОГ ПРЕРВАН ПОЛЬЗОВАТЕЛЕМ")
            print("="*80)
            print(f"📈 Статистика:")
            print(f"  • Сообщений отправлено: {message_count}")
            print(f"  • Всего токенов: {total_tokens_used}")
            print("="*80)
            print("\nДо свидания! 👋\n")
            break


if __name__ == "__main__":
    main()
