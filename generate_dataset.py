import random
import csv

functional_templates = [
    "Система должна сохранять {}",
    "Пользователь должен иметь возможность {}",
    "Система должна выполнять {}",
    "Приложение должно поддерживать {}",
    "Система должна автоматически {}"
]

non_functional_templates = [
    "Система должна работать {}",
    "Время отклика не более {} секунд",
    "Интерфейс должен быть {}",
    "Система должна обеспечивать {}",
    "Приложение должно быть {}"
]

ambiguous_templates = [
    "Система должна работать примерно {}",
    "Интерфейс должен быть достаточно {}",
    "Система должна быть {}",
    "Приложение должно функционировать нормально",
    "Система должна быть удобной"
]

incomplete_templates = [
    "Должна быть возможность {}",
    "Система должна {}",
    "Приложение должно иметь {}",
    "Необходимо {}",
    "Реализовать {}"
]

objects = [
    "данные пользователя",
    "авторизацию",
    "отправку уведомлений",
    "резервное копирование",
    "поиск информации",
    "обработку запросов",
    "регистрацию пользователей",
    "экспорт отчетов",
    "интеграцию с API",
    "логирование действий"
]

qualities = [
    "быстро",
    "стабильно",
    "эффективно",
    "надежно",
    "красиво",
    "удобно",
    "безопасно"
]

rows = []

for _ in range(75):
    rows.append([random.choice(functional_templates).format(random.choice(objects)), "functional"])
    rows.append([random.choice(non_functional_templates).format(random.choice(qualities)), "non_functional"])
    rows.append([random.choice(ambiguous_templates).format(random.choice(qualities)), "ambiguous"])
    rows.append([random.choice(incomplete_templates).format(random.choice(objects)), "incomplete"])

with open("data.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["text", "label"])
    writer.writerows(rows)

print("Датасет создан. Количество строк:", len(rows))