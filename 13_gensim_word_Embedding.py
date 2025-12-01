#!/usr/bin/env python
# coding: utf-8

"""
# ════════════════════════════════════════════════════════════════════════════════
# PROJECT: WORD EMBEDDINGS WITH WORD2VEC USING GENSIM
# ════════════════════════════════════════════════════════════════════════════════
#
# 1. EXECUTIVE SUMMARY
# ────────────────────────────────────────────────────────────────────────────────
# OBJECTIVE:
#   To demonstrate how to train custom Word2Vec embeddings from scratch using 
#   the Gensim library. This tutorial covers web scraping, text preprocessing, 
#   model training, and exploring semantic relationships in the learned vector space.
#
# PROBLEM STATEMENT & CONTEXT:
#   Traditional text representations (Bag-of-Words, TF-IDF) treat words as 
#   independent units, ignoring semantic relationships. Word embeddings solve 
#   this by mapping words to dense vectors where similar words are close in 
#   vector space. This enables models to understand analogies (king - man + 
#   woman ≈ queen) and semantic similarity.
#
# ALGORITHM OVERVIEW:
#   - Word2Vec: A shallow neural network that learns word representations by 
#     predicting context (Skip-Gram) or predicting words from context (CBOW).
#   - Skip-Gram: Given a word, predict surrounding words (better for rare words).
#   - CBOW: Given surrounding words, predict the center word (faster training).
#   - Gensim: Provides an efficient, production-ready implementation of Word2Vec.
#
# DATASET:
#   - Source: Wikipedia article on "Taliban".
#   - Type: Unstructured HTML text.
#   - Preprocessing: Cleaning, tokenization, stopword removal.
#
# EXPECTED OUTCOMES:
#   - A trained Word2Vec model with 100-dimensional word vectors.
#   - Ability to find semantically similar words.
#   - Understanding of vector arithmetic (analogies).
#
# PREREQUISITES:
#   - Python 3.x
#   - Libraries: gensim, nltk, bs4, urllib, re
#   - Internet connection for web scraping.
#
# ────────────────────────────────────────────────────────────────────────────────
# TABLE OF CONTENTS
# ────────────────────────────────────────────────────────────────────────────────
# 1. Theoretical Background (Word Embeddings)
# 2. Setup & Library Imports
# 3. Data Acquisition (Web Scraping)
# 4. Data Preprocessing
# 5. Tokenization (Sentence & Word Level)
# 6. Stopword Removal
# 7. Model Training (Word2Vec)
# 8. Exploring the Embedding Space
# 9. Finding Similar Words
# ════════════════════════════════════════════════════════════════════════════════
"""

# ════════════════════════════════════════════════════════════════════════════════
# STEP 1: THEORETICAL BACKGROUND
# ════════════════════════════════════════════════════════════════════════════════

# WHAT: Define Word Embeddings and their importance.
# WHY: To provide context for the implementation.

### Word Embedding

# Word embeddings are dense vector representations of words that capture semantic relationships and contextual meaning.

##  Unlike traditional bag-of-words or one-hot encodings, which produce high-dimensional and sparse vectors, word embeddings map words into a continuous vector space where similar words are positioned close together. This allows models to better understand relationships such as similarity, analogy, and context.

### Gensim is a popular open-source Python library specialized in topic modeling and vector space modeling for text.

### It provides efficient implementations of several word embedding algorithms, most notably Word2Vec and FastText, and supports both training your own models and loading pre-trained embeddings.

### Gensim is widely used in NLP pipelines due to its ease of use, scalability, and support for large text corpora.

#### Core Algorithms in Gensim:
##### Word2Vec: Developed by Google, Word2Vec learns word embeddings using a shallow neural network. It offers two main training methods:

##### CBOW (Continuous Bag of Words): Predicts a target word from its surrounding context.

##### Skip-Gram: Predicts the surrounding context given a target word.

##### FastText: Developed by Facebook, FastText extends Word2Vec by representing words as bags of character n-grams, enabling better handling of rare and out-of-vocabulary words


# ════════════════════════════════════════════════════════════════════════════════
# STEP 2: SETUP & LIBRARY IMPORTS
# ════════════════════════════════════════════════════════════════════════════════

# WHAT: Import necessary libraries.
# WHY:
#   - 'gensim': For Word2Vec implementation.
#   - 'nltk': For tokenization and stopwords.
#   - 'bs4': For HTML parsing.
#   - 'urllib': For web scraping.
#   - 're': For regex-based text cleaning.

# pip install gensim

# import libraries

import nltk
import urllib
import bs4 as bs
import re
from gensim.models import Word2Vec


# ════════════════════════════════════════════════════════════════════════════════
# STEP 3: DATA ACQUISITION (WEB SCRAPING)
# ════════════════════════════════════════════════════════════════════════════════

# WHAT: Scrape a Wikipedia article.
# WHY: We need a corpus to train the Word2Vec model.
# TECHNICAL FIX: Added User-Agent header to avoid HTTP 403 errors.

# load source

# Create a request object with a User-Agent header to avoid HTTP 403 Forbidden
req = urllib.request.Request(
    "https://en.wikipedia.org/wiki/Taliban",
    data=None,
    headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
)

source = urllib.request.urlopen(req).read()

# source

# Parse the HTML source code using BeautifulSoup with the built-in HTML parser
soup = bs.BeautifulSoup(source, "html.parser")

# soup

# Initialize an empty string to store the extracted text
text = ""

# Loop through all <p> (paragraph) tags found in the HTML
for paragraph in soup.find_all('p'):
    # Append the text content of each paragraph to the 'text' variable
    text += paragraph.text

# text


# ════════════════════════════════════════════════════════════════════════════════
# STEP 4: DATA PREPROCESSING
# ════════════════════════════════════════════════════════════════════════════════

# WHAT: Clean the scraped text.
# WHY: Remove noise (citations, special characters, non-English text).
#
# CLEANING STEPS:
#   1. Remove Wikipedia citation markers [1], [2], etc.
#   2. Convert to lowercase.
#   3. Remove special characters and non-English script.
#   4. Remove broken newlines.
#   5. Normalize whitespace.

# apply preprocessing

# Remove reference tags like [1], [23], etc., commonly found in Wikipedia articles
text = re.sub(r"\[[0-9]*\]", ' ', text)

# Convert all characters in the text to lowercase for uniformity
text = text.lower()

# Remove unwanted special characters, symbols, and specific non-English letters
# The character class includes @, #, $, %, *, (, ), <, >, ?, ', ", ,, :, ;, –, ː, and some specific script letters
text = re.sub(r'[@#\$%\*\(\)\<\>\?\'\",:;–ːالباɛنʃⓘ دَ طَ ِ َ ُوگر]', ' ', text)

# Remove newlines followed by lowercase letters (e.g., '\nword') to clean up broken lines
text = re.sub(r'\n[a-z]*', ' ', text)
text = re.sub(r'\n[...]*', ' ', text)

# Remove specific phonetic and non-English script patterns (e.g., IPA notations and Pashto script)
text = re.sub(r'/ˈtælɪbæn ˈtɑ lɪbɑ n/ pashto طَ ِ َ ْ', ' ', text)

# (Optional) Remove another specific phonetic pattern (currently commented out)
# text = re.sub(r'\[sətɕin te ɳɖulkəɾ\]', ' ', text)

# Replace multiple spaces with a single space to normalize spacing
text = re.sub(r'\s+', ' ', text)

# text


# ════════════════════════════════════════════════════════════════════════════════
# STEP 5: TOKENIZATION (SENTENCE & WORD LEVEL)
# ════════════════════════════════════════════════════════════════════════════════

# WHAT: Break text into sentences, then into words.
# WHY: Word2Vec requires a list of sentences, where each sentence is a list of words.

# STRUCTURE:
#   Input: "I love NLP. It is amazing."
#   Output: [['I', 'love', 'NLP'], ['It', 'is', 'amazing']]

# converted to sentences

sentences = nltk.sent_tokenize(text)

print(sentences)

# Tokenize each sentence into a list of words using NLTK's word_tokenize function
# 'sentences' should be a list of sentence strings before this step
sentences = [nltk.word_tokenize(sentence) for sentence in sentences]

print(sentences)


# ════════════════════════════════════════════════════════════════════════════════
# STEP 6: STOPWORD REMOVAL
# ════════════════════════════════════════════════════════════════════════════════

# WHAT: Remove common words that don't carry much meaning.
# WHY: Stopwords like "the", "is", "and" dilute the semantic signal.
#      Removing them helps the model focus on content words.

# remove stopwords

from nltk.corpus import stopwords
#nltk.download('stopwords')

# For each tokenized sentence in the 'sentences' list
for i in range(len(sentences)):
    # Remove stopwords from the sentence
    # Only keep words that are not in the list of English stopwords
    sentences[i] = [word for word in sentences[i] if word not in stopwords.words('english')]

sentences


# ════════════════════════════════════════════════════════════════════════════════
# STEP 7: MODEL TRAINING (WORD2VEC)
# ════════════════════════════════════════════════════════════════════════════════

# WHAT: Train a Word2Vec model on the preprocessed sentences.
# WHY: To learn dense vector representations of words.

# PARAMETERS:
#   - sentences: List of tokenized sentences (list of lists).
#   - min_count: Ignore words that appear fewer than this many times.
#   - vector_size: Dimensionality of the word vectors (default: 100).
#   - window: Maximum distance between current and predicted word (default: 5).
#   - sg: Training algorithm (0=CBOW, 1=Skip-Gram). Default is CBOW.

# use pretrain model for training

model = Word2Vec(sentences, min_count=1)

# Train a Word2Vec model on your preprocessed and tokenized sentences
# 'sentences' should be a list of lists, where each inner list contains word tokens from a sentence
# min_count=1 means include all words that appear at least once in the corpus (no minimum frequency threshold)

model


# ════════════════════════════════════════════════════════════════════════════════
# STEP 8: EXPLORING THE EMBEDDING SPACE
# ════════════════════════════════════════════════════════════════════════════════

# WHAT: Inspect the learned word vectors.
# WHY: To understand what the model has learned.

vector = model.wv['taliban']

# Returns the embedding vector for 'taliban'
vector

model.wv['taliban'].shape


# ════════════════════════════════════════════════════════════════════════════════
# STEP 9: FINDING SIMILAR WORDS
# ════════════════════════════════════════════════════════════════════════════════

# WHAT: Use cosine similarity to find words with similar embeddings.
# WHY: To validate that the model has learned meaningful semantic relationships.
#
# FUNCTION: most_similar()
#   - Returns the top-N words most similar to the query word.
#   - Similarity is measured using cosine distance in the vector space.

#  find similer words

model.wv.most_similar('pakistan')

# returns the top-N words in your Word2Vec model that are most similar to "pakistan",

# ex- 2

model.wv.most_similar('women')


"""
# ════════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY & CONCLUSION
# ════════════════════════════════════════════════════════════════════════════════
#
# RECAP:
#   We successfully trained a Word2Vec model from scratch:
#   1. Scraped a Wikipedia article.
#   2. Cleaned and tokenized the text.
#   3. Trained a Word2Vec model using Gensim.
#   4. Explored the learned embeddings and found similar words.
#
# KEY TAKEAWAYS:
#   - Word2Vec learns semantic relationships purely from word co-occurrence patterns.
#   - The quality of embeddings depends heavily on corpus size and diversity.
#   - min_count should be tuned based on corpus size (higher for larger corpora).
#   - Skip-Gram (sg=1) is better for small datasets and rare words.
#   - CBOW (sg=0) is faster and works well for frequent words.
#
# LIMITATIONS OF THIS IMPLEMENTATION:
#   - Small corpus: A single Wikipedia article is insufficient for high-quality 
#     embeddings. Production models use millions of documents.
#   - No hyperparameter tuning: We used default values for vector_size, window, etc.
#   - No evaluation: We didn't measure performance on analogy tasks or similarity benchmarks.
#
# PRACTICAL APPLICATION:
#   - Use pre-trained embeddings (Google News, GloVe) for most tasks.
#   - Train custom embeddings only when domain-specific vocabulary is critical 
#     (e.g., medical, legal, or technical texts).
#   - Word embeddings can be used as input to LSTMs, CNNs, or Transformers.
#
# NEXT STEPS:
#   - Load pre-trained Word2Vec models (e.g., Google News 300-dimensional vectors).
#   - Experiment with FastText for handling out-of-vocabulary words.
#   - Use embeddings in a downstream task (sentiment analysis, NER).
#   - Explore contextualized embeddings (BERT, ELMo) for better performance.
#
# ════════════════════════════════════════════════════════════════════════════════
"""
