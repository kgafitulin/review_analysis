# Amazon Reviews Market Analysis

This Python script performs data cleaning, preprocessing, and sentiment analysis on Amazon product reviews to prepare data for market analysis.

## Features

- **Data Loading & Sampling**: Loads Amazon reviews dataset and takes a random sample for analysis
- **Data Cleaning**: 
  - Removes unnecessary columns
  - Renames columns for clarity
  - Converts timestamps to readable dates
  - Handles missing values and duplicates
- **Text Preprocessing**:
  - Converts text to lowercase
  - Removes HTML tags and special characters
  - Normalizes whitespace
  - Adds text length and word count features
- **Sentiment Analysis**: Uses TextBlob to analyze sentiment polarity and subjectivity
- **Visualization**: Creates distribution plots of ratings

## Requirements

- Python 3.x
- pandas
- textblob
- nltk
- matplotlib
- seaborn

## Installation

1. Install required packages:
```bash
pip install pandas textblob nltk matplotlib seaborn
```

2. Download NLTK data (automatically handled in the script):
```python
import nltk
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
```

## Usage

1. Place the `Reviews.csv` file in the same directory as the script
2. Run the script:
```bash
python market_an.py
```

## Input

- `Reviews.csv`: Amazon reviews dataset with columns including Id, ProductId, UserId, Score, Text, Time

## Output

- `cleaned_reviews.csv`: Processed dataset with cleaned text and sentiment analysis
- `rating_distribution.png`: Visualization of rating distribution

## Data Processing Steps

1. Load and sample 10,000 reviews
2. Select relevant columns and rename them
3. Convert timestamps to datetime format
4. Remove duplicates and handle missing values
5. Clean review text (lowercase, remove HTML/special chars, normalize spaces)
6. Add text length and word count features
7. Perform sentiment analysis (polarity, subjectivity, labels)
8. Generate rating distribution plot

## Analysis Features Added

- `clean_text`: Preprocessed review text
- `review_length`: Character count of cleaned text
- `word_count`: Word count of cleaned text
- `sentiment_polarity`: Sentiment polarity score (-1 to 1)
- `sentiment_subjectivity`: Subjectivity score (0 to 1)
- `sentiment_label`: Categorized sentiment (positive/negative/neutral)
