#!/usr/bin/env python
# coding: utf-8

# ================================================================
# EXECUTIVE SUMMARY : Twitter text preprocessing** using Python's  built-in `re` module
# ================================================================
# This project demonstrates **Twitter text preprocessing** using Python's  built-in `re` module for regular expressions and `pandas` for data handling.

# Purpose:
# - To clean raw tweets by removing noise such as URLs, mentions, hashtags,
#   HTML tags, digits, punctuation, and unnecessary whitespace.
# - To prepare text data for downstream tasks like sentiment analysis,
#   topic modeling, or machine learning classification.

# Why it matters:
# - Real-world text data (like tweets) is messy and unstructured.
# - Recruiters value candidates who can showcase end-to-end preprocessing
#   pipelines, explain regex usage, and prepare clean datasets for modeling.

# Techniques highlighted:
# - Case normalization (lowercasing).
# - Regex-based removal of unwanted tokens.
# - Handling categorical text data with Pandas.
# - Creating reusable cleaning functions.
#
# ================================================================


# ==== Step 1: Import Libraries ====
import re
import pandas as pd


# ==== Step 2: Load Dataset ====
twitter = pd.read_csv('twitter.csv')
print("Number of tweets:", len(twitter))
twitter.head()  # Inspect first few rows


# ==== Step 3: Preprocessing - Case Normalization ====
# Convert all text to lowercase for consistency.
twitter['data'] = twitter['data'].str.lower()

# For simplicity, focus only on the 'data' column.
twitter = twitter['data']
print(type(twitter))  # Confirm data type


# ==== Step 4: Define Cleaning Function ====
def twitter_cleaned(data):
    """
    Cleans raw tweet text using regex substitutions.
    
    Steps:
    1. Remove URLs (http/https links).
    2. Remove mentions (@username).
    3. Remove hashtags (#hashtag).
    4. Remove HTML/XML tags.
    5. Remove non-word characters (punctuation, special chars).
    6. Remove digits.
    7. Remove single characters (isolated letters).
    8. Trim leading/trailing spaces.
    9. Replace multiple spaces with a single space.
    
    Returns:
        Cleaned string.
    """
    data = re.sub(r'https?://\S+', '', data)       # URLs
    data = re.sub(r'@\w+', '', data)               # Mentions
    data = re.sub(r'#\w+', '', data)               # Hashtags
    data = re.sub(r'<[^>]+>', '', data)            # HTML tags
    data = re.sub(r'\W', ' ', data)                # Non-word chars
    data = re.sub(r'\d', ' ', data)                # Digits
    data = re.sub(r'\b[a-zA-Z]\b', ' ', data)      # Single letters
    data = re.sub(r'^\s+|\s+$', '', data)          # Trim spaces
    data = re.sub(r'\s+', ' ', data)               # Collapse spaces
    return data


# ==== Step 5: Apply Cleaning Function ====
# Convert to string type before applying regex cleaning.
twitter = twitter.astype(str)
twitter = pd.DataFrame(twitter, columns=['data'])
twitter['clean_data'] = twitter['data'].apply(twitter_cleaned)


# ==== Step 6: Inspect Cleaned Tweets ====
print("Sample cleaned tweets:")
print(twitter['clean_data'].head())

# Inspect a specific cleaned tweet (index 95 as example).
print("Tweet at index 95 (cleaned):")
print(twitter['clean_data'][95])


# ================================================================
# FINAL SUMMARY
# ================================================================

# - We successfully cleaned raw Twitter text using regex and Pandas.
# - Key preprocessing steps included lowercasing, removing URLs, mentions,
#   hashtags, digits, punctuation, and collapsing whitespace.
# - The reusable `twitter_cleaned()` function ensures consistent cleaning
#   across datasets.
# - Cleaned tweets are now ready for advanced NLP tasks such as sentiment
#   analysis, topic modeling, or machine learning classification.
#

# ================================================================