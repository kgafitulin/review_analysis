import pandas as pd
import re

df = pd.read_csv("Reviews.csv")

# Для тестирования берем sample
df = df.sample(10000, random_state=42)

print(df.head())
print(df.info())

print(df.shape)          # размер
print(df.columns)        # колонки
print(df['Score'].value_counts())  # распределение оценок

cols_to_keep = [
    'Id', 'ProductId', 'UserId', 
    'Score', 'Text', 'Time'
]

df = df[cols_to_keep]

df = df.rename(columns={
    'Id': 'review_id',
    'ProductId': 'product_id',
    'UserId': 'user_id',
    'Score': 'rating',
    'Text': 'review_text',
    'Time': 'review_time'
})

# Приводим дату в нормальный вид
df['review_time'] = pd.to_datetime(df['review_time'], unit='s') 

# Проверяем на пропуски
print(df.isnull().sum())

# Проверяем на дубликаты
print(df.duplicated().sum())
df = df.drop_duplicates()
print(f"Duplicates after removal: {df.duplicated().sum()}")
print(f"New shape: {df.shape}")

# Проверяем на выбросы в рейтингах
print(df['rating'].describe())

# Чистим текст отзывов от HTML, спецсимволов и лишних пробелов
def clean_text(text):
    if not isinstance(text, str):
        return ''
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)  # HTML
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # спецсимволы
    text = re.sub(r'\s+', ' ', text).strip()  # лишние пробелы
    return text

# Более эффективная очистка с использованием pandas
df['clean_text'] = df['review_text'].fillna('').str.lower()
df['clean_text'] = df['clean_text'].str.replace(r'<.*?>', '', regex=True)  # HTML
df['clean_text'] = df['clean_text'].str.replace(r'[^a-zA-Z\s]', '', regex=True)  # спецсимволы
df['clean_text'] = df['clean_text'].str.replace(r'\s+', ' ', regex=True).str.strip()  # лишние пробелы

df = df[df['clean_text'] != '']
# Добавляем новые признаки: длина отзыва и количество слов
df['review_length'] = df['clean_text'].apply(len)
df['word_count'] = df['clean_text'].apply(lambda x: len(x.split()))

print(df.head())


# Сохраняем очищенные данные в новый CSV файл
df.to_csv('cleaned_reviews.csv', index=False)

from textblob import TextBlob as tb

# Скачиваем необходимые данные для NLTK, если нужно
import nltk
nltk.download('punkt', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)

# Добавляем признаки полярности и субъективности
df['sentiment_polarity'] = df['clean_text'].apply(lambda x: tb(x).sentiment.polarity)
df['sentiment_subjectivity'] = df['clean_text'].apply(lambda x: tb(x).sentiment.subjectivity)

# Классифицируем отзывы по полярности
df['sentiment_label'] = df['sentiment_polarity'].apply(lambda x: 'positive' if x > 0 else ('negative' if x < 0 else 'neutral'))

print(df[['rating', 'sentiment_polarity', 'sentiment_label']].head())


import matplotlib.pyplot as plt
import seaborn as sb

# Рейтинг распределение
plt.figure(figsize=(8, 5))
sb.countplot(data=df, x='rating')
plt.title('Rating Distribution')
plt.savefig('rating_distribution.png')
plt.close()

# Распределение длины отзывов
if 'sentiment_polarity' in df.columns:
    plt.figure(figsize=(8, 5))
    sb.histplot(df['sentiment_polarity'], bins=20, kde=True)
    plt.title('Sentiment Polarity Distribution')
    plt.savefig('sentiment_polarity_distribution.png')
    plt.close()

# Сводная информация по рейтингу
summary = df.groupby('rating')[['review_length', 'word_count']].mean()
print("Summary by Rating:")
print(summary)

# Топ 10 продуктов по количеству отзывов
top_products = df['product_id'].value_counts().head(10)
print("Top 10 Products by Review Count:")
print(top_products)