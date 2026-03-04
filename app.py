import streamlit as st
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import csv
import io
from datetime import datetime

# =========================
# Настройка страницы
# =========================
st.set_page_config(
    page_title="ИИ-ассистент анализа требований",
    page_icon="📋",
    layout="wide"
)

# =========================
# Светлая тема + стили
# =========================
st.markdown("""
<style>
    /* Основной фон */
    .stApp {
        background-color: #f8f9fb;
        color: #1a1a2e;
    }

    /* Главный заголовок */
    .main-header {
        background: linear-gradient(135deg, #2563eb, #1d4ed8);
        color: white;
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 20px rgba(37, 99, 235, 0.25);
    }
    .main-header h1 {
        font-size: 1.8rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .main-header p {
        margin: 0.4rem 0 0;
        opacity: 0.85;
        font-size: 0.95rem;
    }

    /* Карточки */
    .card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.06);
        margin-bottom: 1.2rem;
        border: 1px solid #e8ecf0;
    }
    .card h3 {
        font-size: 1rem;
        font-weight: 600;
        color: #374151;
        margin-bottom: 0.8rem;
    }

    /* Примеры */
    .example-chip {
        display: inline-block;
        background: #eff6ff;
        color: #2563eb;
        border: 1px solid #bfdbfe;
        padding: 0.35rem 0.8rem;
        border-radius: 20px;
        font-size: 0.8rem;
        margin: 0.25rem;
        cursor: pointer;
        transition: all 0.2s;
    }
    .example-chip:hover {
        background: #dbeafe;
    }

    /* Результат */
    .result-badge {
        display: inline-block;
        padding: 0.4rem 1rem;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.9rem;
    }
    .badge-functional { background: #dcfce7; color: #166534; }
    .badge-non_functional { background: #dbeafe; color: #1e40af; }
    .badge-ambiguous { background: #fef9c3; color: #854d0e; }
    .badge-incomplete { background: #fee2e2; color: #991b1b; }

    /* История */
    .history-item {
        background: #f8fafc;
        border-left: 3px solid #2563eb;
        padding: 0.7rem 1rem;
        margin-bottom: 0.6rem;
        border-radius: 0 8px 8px 0;
        font-size: 0.85rem;
    }
    .history-meta {
        color: #6b7280;
        font-size: 0.75rem;
        margin-top: 0.2rem;
    }

    /* Кнопки */
    .stButton > button {
        background: linear-gradient(135deg, #2563eb, #1d4ed8);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        font-size: 0.95rem;
        transition: all 0.2s;
        box-shadow: 0 2px 8px rgba(37,99,235,0.3);
        min-width: 160px;
        max-width: 200px;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 16px rgba(37,99,235,0.4);
    }

    /* Текстовое поле */
    .stTextArea textarea {
        border-radius: 10px;
        border: 1.5px solid #e2e8f0;
        font-size: 0.95rem;
        background: white;
        color: #1a1a2e !important;
    }
    .stTextArea textarea:focus {
        border-color: #2563eb;
        box-shadow: 0 0 0 3px rgba(37,99,235,0.1);
        color: #1a1a2e !important;
    }
    /* Selectbox текст */
    .stSelectbox > div > div {
        color: #1a1a2e !important;
        background: white !important;
    }

    /* Боковая панель */
    .css-1d391kg, [data-testid="stSidebar"] {
        background: white;
        border-right: 1px solid #e8ecf0;
    }

    /* Прогресс-бар вероятности */
    .prob-bar-container {
        margin: 0.4rem 0;
    }
    .prob-label {
        display: flex;
        justify-content: space-between;
        font-size: 0.82rem;
        color: #374151;
        margin-bottom: 2px;
    }
    .prob-bar-bg {
        background: #e5e7eb;
        border-radius: 4px;
        height: 8px;
        overflow: hidden;
    }
    .prob-bar-fill {
        height: 100%;
        border-radius: 4px;
        background: linear-gradient(90deg, #2563eb, #60a5fa);
        transition: width 0.5s ease;
    }

    /* Скрыть стандартные элементы Streamlit */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# =========================
# Загрузка модели и данных
# =========================
@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    df = pd.read_csv("data.csv")
    return model, vectorizer, df

model, vectorizer, df = load_model()

# =========================
# История запросов
# =========================
if "history" not in st.session_state:
    st.session_state.history = []

# =========================
# Примеры требований
# =========================
EXAMPLES = [
    "Система должна сохранять данные пользователя",
    "Время отклика не более 2 секунд",
    "Приложение должно работать примерно быстро",
    "Должна быть возможность",
    "Система должна поддерживать авторизацию через OAuth",
    "Интерфейс должен быть удобным",
]

VAGUE_WORDS = ["примерно", "достаточно", "быстро", "удобно", "красиво", "нормально", "эффективно", "качественно"]

TYPE_LABELS = {
    "functional": ("Функциональное", "badge-functional"),
    "non_functional": ("Нефункциональное", "badge-non_functional"),
    "ambiguous": ("Размытое", "badge-ambiguous"),
    "incomplete": ("Неполное", "badge-incomplete"),
}

RECOMMENDATIONS = {
    "ambiguous": " Уточните формулировку и добавьте измеримые параметры (например: время отклика ≤ 2 секунды).",
    "incomplete": " Добавьте конкретное действие или объект требования.",
    "non_functional": " Нефункциональное требование (производительность, надёжность, безопасность и т.д.).",
    "functional": " Функциональное требование — описывает конкретное действие системы.",
}

# =========================
# Боковая панель
# =========================
with st.sidebar:
    st.markdown("""
    <div style='padding:1rem 0 0.5rem;'>
        <div style='font-size:1.1rem;font-weight:700;color:#1e40af;'> ИИ-ассистент</div>
        <div style='height:1px;background:#e5e7eb;margin:0.8rem 0;'></div>
        <div style='font-size:0.9rem;font-weight:600;color:#374151;margin-bottom:0.6rem;'> История запросов</div>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.history:
        if st.button("🗑 Очистить историю", use_container_width=True):
            st.session_state.history = []
            st.rerun()

        for item in reversed(st.session_state.history[-10:]):
            st.markdown(f"""
            <div class='history-item'>
                <div>{item['text'][:60]}{'...' if len(item['text']) > 60 else ''}</div>
                <div class='history-meta'>
                    {item['type_label']} · {item['time']}
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='height:1px;background:#e5e7eb;margin:0.8rem 0;'></div>", unsafe_allow_html=True)
        st.markdown("<div style='font-size:0.9rem;font-weight:600;color:#374151;margin-bottom:0.5rem;'> Экспорт истории</div>", unsafe_allow_html=True)
        csv_buf = io.StringIO()
        writer = csv.DictWriter(csv_buf, fieldnames=["time", "text", "type", "duplicate", "vague_words"])
        writer.writeheader()
        for item in st.session_state.history:
            writer.writerow({
                "time": item["time"],
                "text": item["text"],
                "type": item["type"],
                "duplicate": item.get("duplicate", ""),
                "vague_words": item.get("vague_words", ""),
            })
        st.download_button(
            " Скачать CSV",
            data=csv_buf.getvalue(),
            file_name="requirements_history.csv",
            mime="text/csv",
            use_container_width=True
        )
    else:
        st.markdown("<div style='color:#9ca3af;font-size:0.85rem;padding:0.5rem 0;'>История пуста</div>", unsafe_allow_html=True)

# =========================
# Основной контент
# =========================
st.markdown("""
<div class='main-header'>
    <h1> ИИ-ассистент анализа технических требований</h1>
    <p>Классификация, проверка качества и рекомендации по улучшению требований</p>
</div>
""", unsafe_allow_html=True)

col_main, col_side = st.columns([2, 1])

with col_main:
    # Примеры
    st.markdown("<div class='card'><h3> Примеры требований (нажмите чтобы вставить)</h3>", unsafe_allow_html=True)
    chips_html = "".join([f"<span class='example-chip'>{ex}</span>" for ex in EXAMPLES])
    st.markdown(chips_html + "</div>", unsafe_allow_html=True)

    # Выбор примера через selectbox
    selected_example = st.selectbox("Или выберите пример:", ["— выберите пример —"] + EXAMPLES, label_visibility="collapsed")
    default_text = selected_example if selected_example != "— выберите пример —" else ""

    # Ввод текста
    text_input = st.text_area(
        "Текст требования",
        value=default_text,
        height=120,
        placeholder="Введите требование для анализа..."
    )

    analyze_btn = st.button("🔍 Анализировать")

with col_side:
    st.markdown("""
    <div class='card'>
        <h3> Типы требований</h3>
        <div style='font-size:0.83rem;line-height:1.8;'>
            <span class='result-badge badge-functional'>Функциональное</span><br>
            Описывает действие системы<br><br>
            <span class='result-badge badge-non_functional'>Нефункциональное</span><br>
            Производительность, надёжность<br><br>
            <span class='result-badge badge-ambiguous'>Размытое</span><br>
            Неточная формулировка<br><br>
            <span class='result-badge badge-incomplete'>Неполное</span><br>
            Отсутствует объект/действие
        </div>
    </div>
    """, unsafe_allow_html=True)

# =========================
# Анализ
# =========================
if analyze_btn:
    if text_input.strip() == "":
        st.warning(" Введите текст требования.")
    else:
        vec = vectorizer.transform([text_input])
        prediction = model.predict(vec)[0]
        proba = model.predict_proba(vec)[0]
        classes = model.classes_

        label, badge_cls = TYPE_LABELS.get(prediction, (prediction, "badge-functional"))

        st.markdown("---")
        st.markdown("###  Результаты анализа")

        res_col1, res_col2 = st.columns([1, 1])

        with res_col1:
            st.markdown(f"""
            <div class='card'>
                <h3>Тип требования</h3>
                <span class='result-badge {badge_cls}' style='font-size:1.1rem;padding:0.5rem 1.4rem;'>
                    {label}
                </span>
                <div style='margin-top:1rem;font-size:0.85rem;color:#6b7280;'>
                    {RECOMMENDATIONS.get(prediction, '')}
                </div>
            </div>
            """, unsafe_allow_html=True)

        with res_col2:
            prob_html = "<div class='card'><h3>Вероятности по классам</h3>"
            for cls, p in zip(classes, proba):
                lbl, _ = TYPE_LABELS.get(cls, (cls, ""))
                pct = round(p * 100, 1)
                prob_html += f"""
                <div class='prob-bar-container'>
                    <div class='prob-label'><span>{lbl}</span><span>{pct}%</span></div>
                    <div class='prob-bar-bg'><div class='prob-bar-fill' style='width:{pct}%'></div></div>
                </div>"""
            prob_html += "</div>"
            st.markdown(prob_html, unsafe_allow_html=True)

        # Проверки
        checks_col1, checks_col2 = st.columns(2)
        duplicate_info = ""
        vague_info = ""

        with checks_col1:
            all_vecs = vectorizer.transform(df["text"])
            similarities = cosine_similarity(vec, all_vecs)
            max_sim = similarities.max()
            max_index = similarities.argmax()

            if max_sim > 0.8:
                duplicate_info = df.iloc[max_index]["text"]
                st.markdown(f"""
                <div class='card' style='border-left:4px solid #ef4444;'>
                    <h3> Возможный дубликат</h3>
                    <div style='font-size:0.85rem;color:#374151;'>
                        <b>Похожее требование:</b><br>
                        {df.iloc[max_index]['text']}<br>
                        <span style='color:#ef4444;font-weight:600;'>Сходство: {round(max_sim*100,1)}%</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class='card' style='border-left:4px solid #22c55e;'>
                    <h3> Дубликатов не найдено</h3>
                    <div style='font-size:0.85rem;color:#6b7280;'>Требование уникально в базе.</div>
                </div>
                """, unsafe_allow_html=True)

        with checks_col2:
            found_vague = [w for w in VAGUE_WORDS if w in text_input.lower()]
            vague_info = ", ".join(found_vague)

            if found_vague:
                st.markdown(f"""
                <div class='card' style='border-left:4px solid #f59e0b;'>
                    <h3> Размытые слова</h3>
                    <div style='font-size:0.85rem;'>
                        Обнаружены: <b style='color:#b45309;'>{', '.join(found_vague)}</b><br>
                        <span style='color:#6b7280;'>Замените на конкретные параметры.</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            elif len(text_input.split()) < 3:
                st.markdown("""
                <div class='card' style='border-left:4px solid #f59e0b;'>
                    <h3> Требование неполное</h3>
                    <div style='font-size:0.85rem;color:#6b7280;'>Слишком короткое — добавьте детали.</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class='card' style='border-left:4px solid #22c55e;'>
                    <h3> Формулировка чёткая</h3>
                    <div style='font-size:0.85rem;color:#6b7280;'>Размытых слов не обнаружено.</div>
                </div>
                """, unsafe_allow_html=True)

        # Сохранение в историю
        st.session_state.history.append({
            "time": datetime.now().strftime("%H:%M"),
            "text": text_input,
            "type": prediction,
            "type_label": label,
            "duplicate": duplicate_info,
            "vague_words": vague_info,
        })