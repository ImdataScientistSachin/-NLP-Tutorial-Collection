#!/usr/bin/env python
# coding: utf-8

# ================================================================
# EXECUTIVE SUMMARY : Bag of Words (BoW) model in Natural Language Processing (NLP).
# ================================================================

# This script demonstrates the **Bag of Words (BoW)** model, one of the most fundamental techniques in Natural Language Processing (NLP). 
#### Used to convert text into numerical features that machine learning algorithms can process. It represents text as an unordered collection (a "bag") of words, focusing solely on the frequency of each word's occurrence in a document while ignoring grammar, word order, and syntax

# Purpose:
# - Convert raw text into numerical features that machine learning algorithms can process.
# - Show how text preprocessing, tokenization, and frequency counting work in practice.

# Why It Matters:
# - Recruiters and hiring managers value candidates who can explain *why* a technique 
#   is used, not just how. BoW is a cornerstone of NLP pipelines, often used in 
#   sentiment analysis, spam detection, and document classification.

# Key Techniques Demonstrated:
# - Text preprocessing (lowercasing, regex cleaning).
# - Tokenization using NLTK.
# - Word frequency counting with dictionaries and `collections.Counter`.
# - Feature vector construction using most frequent words.
# - Sparse matrix representation with NumPy arrays.
#
# This script is written as a **tutorial-style report**: every step is explained 
# with comments so readers can understand both the code and the reasoning behind it.
# ================================================================


# ## The Bag of Words (BoW) 
# The Bag of Words (BoW) model represents text as an unordered collection ("bag") of words.
# It focuses solely on word frequency, ignoring grammar, syntax, and word order.
#
# Steps:
# 1. Vocabulary Creation: Build a list of all unique words.
# 2. Vectorization: Represent each document as a vector of word counts.
# 3. Counting: Count frequency of each word in each document.
# 4. Result: High-dimensional sparse vectors suitable for ML models.


# ==== Step 1: Prepare Input Text ====
# We start with a sample paragraph (Leonardo DiCaprio's Oscar speech).
# This raw text will be transformed into structured numerical features.

paragraph = """ Thank you all so very much. Thank you to the Academy. Thank you to all of you in this room. I have to congratulate the other incredible nominees this year. The Revenant was the product of the tireless efforts of an unbelievable cast and crew. First off, to my brother in this endeavor, Mr. Tom Hardy. Tom, your talent on screen can only be surpassed by your friendship off screen … thank you for creating a transcendent cinematic experience. Thank you to everybody at Fox and New Regency … my entire team. I have to thank everyone from the very onset of my career … To my parents; none of this would be possible without you. And to my friends, I love you dearly; you know who you are. """

# Display the raw paragraph (optional, useful for inspection)
paragraph


# ==== Step 2: Import Required Libraries ====
# - re: Regular expressions for text cleaning.
# - nltk: Natural Language Toolkit for tokenization.
# - numpy: Numerical arrays for feature representation.

import re
import nltk
import numpy as np


# ==== Step 3: Sentence Tokenization ====
# Tokenization splits the paragraph into individual sentences.
# This is the first step in structuring raw text for analysis.

dataset = nltk.sent_tokenize(paragraph)
dataset   # Inspect the list of sentences


# ==== Step 4: Preprocessing Sentences ====

# Preprocessing ensures consistency and reduces noise in the data.
# Techniques applied:
# - Lowercasing: standardizes text.
# - Regex cleaning: removes punctuation and special characters.
# - Whitespace normalization: avoids irregular spacing.

for i in range(len(dataset)):
    dataset[i] = dataset[i].lower()
    dataset[i] = re.sub(r'\W',' ', dataset[i])     # Replace non-word chars with space
    dataset[i] = re.sub(r'\s+$','',dataset[i])     # Remove trailing spaces
    dataset[i] = re.sub(r'\s+',' ',dataset[i])     # Replace multiple spaces with single space

dataset   # Inspect cleaned sentences


# ==== Step 5: Word Frequency Counting ====

# We now build a dictionary of word counts.
# This step is crucial because BoW relies on word frequency as features.

word2count = {}  # Initialize empty dictionary

for data in dataset:
    words = nltk.word_tokenize(data)  # Tokenize sentence into words
    for word in words:
        if word not in word2count.keys():
            word2count[word] = 1
        else:
            word2count[word] += 1

word2count   # Inspect dictionary of word frequencies


# ==== Step 6: Select Top Frequent Words ====

# Using `heapq.nlargest`, we select the top-N most frequent words.
# This acts as a dimensionality reduction technique (hyperparameter: N=6).
# Why it matters: reduces sparsity and focuses on most informative words.

import heapq
freq_words = heapq.nlargest(6, word2count, key=word2count.get)

freq_words   # Example output: ['thank', 'you', 'to', 'my', 'the', 'and']

# hyperparameter : select frequent words = 6
# Select the 6 words with the highest frequency from the word2count dictionary .
# freq_words now contains the top 6 most frequent words in the dataset
# For example: ['the', 'and', 'to', 'of', 'a', 'in']


# ==== Step 7: Construct Feature Vectors ====

# For each sentence, we create a binary vector:
# - 1 if the frequent word is present.
# - 0 if absent.
#
# This is the essence of BoW: representing text as numerical vectors.

X = []   
for data in dataset:            # Iterate over each text entry in the dataset, e.g. "thank you all so very much"
    vertor = []                 # Initialize a new vector for the current document
    for word in freq_words:
        if word in nltk.word_tokenize(data):
            vertor.append(1)              # Append 1 if the word is present, otherwise 0
        else:
            vertor.append(0)
    X.append(vertor)

X   # Inspect binary vectors


# ==== Step 8: Convert to NumPy Array ====

# Converting to NumPy array allows efficient numerical computation.
# Shape of array = (number of sentences, number of frequent words).
# This is the final BoW representation.

X = np.array(X)
print(X.shape)   # Dimensions of feature matrix
X


# ==== Step 9: Alternative Approach Using Counter ====

# `collections.Counter` is a Pythonic way to count word frequencies.
# It simplifies dictionary operations and is optimized for counting hashable objects.
#  collections.Counter is specifically designed for counting hashable objects like words. It automatically handles counting without needing to check if the key exists.

from collections import Counter

word2count2 = Counter()  # Initialize Counter

for datas in dataset:
    words = nltk.word_tokenize(datas)    # Tokenize text into words
    word2count2.update(words)            # Update counts for all words in the current text .

print(word2count2.most_common(6))  # Display top 6 words with counts
word2count2


# ================================================================
# FINAL SUMMARY
# ================================================================
# ✅ We successfully implemented the Bag of Words (BoW) model.
# ✅ Preprocessing ensured clean and consistent text.
# ✅ Tokenization split text into sentences and words.
# ✅ Word frequency analysis identified the most common terms.
# ✅ Feature vectors were constructed to represent text numerically.
#
# Model Validity:
# - BoW is simple yet powerful for tasks like text classification.
# - Limitations: ignores word order and semantics, leading to loss of context.
# - Strength: provides a baseline representation for more advanced models 
#   (e.g., TF-IDF, Word2Vec, Transformers).
#

# ================================================================