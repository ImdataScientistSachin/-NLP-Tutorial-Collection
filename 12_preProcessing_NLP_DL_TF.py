#!/usr/bin/env python
# coding: utf-8

"""
# ════════════════════════════════════════════════════════════════════════════════
# PROJECT: TEXT PREPROCESSING FOR DEEP LEARNING WITH TENSORFLOW
# ════════════════════════════════════════════════════════════════════════════════
#
# 1. EXECUTIVE SUMMARY
# ────────────────────────────────────────────────────────────────────────────────
# OBJECTIVE:
#   To demonstrate the essential text preprocessing techniques required for 
#   deep learning models using TensorFlow/Keras. This tutorial covers the 
#   complete pipeline from raw text to model-ready numerical tensors.
#
# PROBLEM STATEMENT & CONTEXT:
#   Neural networks cannot process raw text. Unlike traditional ML (which uses 
#   TF-IDF or BOW), deep learning models require text to be converted into 
#   fixed-length numerical sequences. This script demonstrates the standard 
#   preprocessing workflow used in modern NLP with frameworks like TensorFlow.
#
# ALGORITHM OVERVIEW:
#   - Tokenization: Converting words to unique integer IDs.
#   - Vocabulary Management: Building and limiting the word index.
#   - OOV Handling: Managing Out-of-Vocabulary words with special tokens.
#   - Padding: Creating uniform-length sequences for batch processing.
#
# KEY CONCEPTS:
#   1. Tokenizer: Maps words to integers based on frequency.
#   2. Sequences: Lists of integers representing sentences.
#   3. OOV Token: A placeholder for unknown words (e.g., <oov>).
#   4. Padding: Adding zeros to make all sequences the same length.
#
# EXPECTED OUTCOMES:
#   - Understanding of TensorFlow's text preprocessing utilities.
#   - Ability to prepare text data for LSTM, GRU, or Transformer models.
#   - Knowledge of handling variable-length sequences.
#
# PREREQUISITES:
#   - Python 3.x
#   - Libraries: tensorflow, keras
#   - Basic understanding of neural networks.
#
# ────────────────────────────────────────────────────────────────────────────────
# TABLE OF CONTENTS
# ────────────────────────────────────────────────────────────────────────────────
# 1. Setup & Library Imports
# 2. Tokenization Basics
# 3. Text-to-Sequence Conversion
# 4. Handling Out-of-Vocabulary (OOV) Words
# 5. Padding Sequences (Pre & Post)
# 6. Truncation Strategies
# ════════════════════════════════════════════════════════════════════════════════
"""

# ════════════════════════════════════════════════════════════════════════════════
# STEP 1: SETUP & LIBRARY IMPORTS
# ════════════════════════════════════════════════════════════════════════════════
# WHAT: Import TensorFlow preprocessing utilities.
# WHY:
#   - 'Tokenizer': Core class for text-to-integer conversion.
#   - 'pad_sequences': Utility for creating uniform-length sequences.

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow import keras

# #### The Tokenizer class from tensorflow.keras.preprocessing.text is a text preprocessing utility in TensorFlow designed to convert raw text into numerical sequences for machine learning models.

# #### The Tokenizer performs text tokenization (splitting text into smaller units like words) and integer encoding (mapping tokens to unique integers). Its primary use cases include:

# ##### Text-to-sequence conversion: Transforms sentences into sequences of integers for neural network input.

# ##### Vocabulary management: Automatically builds a word index dictionary based on text frequency



# ════════════════════════════════════════════════════════════════════════════════
# STEP 2: TOKENIZATION BASICS
# ════════════════════════════════════════════════════════════════════════════════
# WHAT: Learn how to create a vocabulary from text.
# WHY: The first step in any NLP pipeline is to map words to numbers.
#
# PROCESS:
#   1. Define a corpus (list of sentences).
#   2. Initialize a Tokenizer with a max vocabulary size.
#   3. Fit the tokenizer on the corpus (builds the word_index).
#   4. Inspect the word_index (word -> integer mapping).

# Example corpus
sentences = [
    "I love my bycycle",
    "I love my cat",
    "I love my dog, he is a special one"
]

# Initialize Tokenizer
# PARAMETER: num_words=100 -> Keep only the top 100 most frequent words
tokenizer = Tokenizer(num_words=100)

# Fit on texts
# WHAT: Analyzes the corpus and builds the vocabulary.
# RESULT: Creates word_index (word-to-integer mapping) and word_counts (frequency statistics).
tokenizer.fit_on_texts(sentences)

# Extract the word index
word_index = tokenizer.word_index

print("WORD INDEX:")
print(word_index)
# Expected output: {'i': 1, 'love': 2, 'my': 3, 'bycycle': 4, 'cat': 5, ...}
# Note: Words are sorted by frequency (most common = lowest index).


# ════════════════════════════════════════════════════════════════════════════════
# STEP 3: TEXT-TO-SEQUENCE CONVERSION
# ════════════════════════════════════════════════════════════════════════════════
# WHAT: Convert sentences into lists of integers.
# WHY: Neural networks require numerical input.
#
# FUNCTION: texts_to_sequences()
#   - Replaces each word with its corresponding integer from word_index.
#   - Words not in the vocabulary are ignored (dropped).

# New corpus
sentences = [
    "I love my dog full",
    "I love my cat",
    "you love my dog very much",
    "Do you think my dog is awesome"
]

# Reinitialize and fit tokenizer
tokenizer = Tokenizer(num_words=100)
tokenizer.fit_on_texts(sentences)
word_index = tokenizer.word_index

print("\nWORD INDEX:")
print(word_index)

# Convert text sentences to integer sequences using learned vocabulary
sequences = tokenizer.texts_to_sequences(sentences)

print("\nSEQUENCES:")
print(sequences)
# Example: "I love my dog" -> [1, 2, 3, 4]

# Test on unseen data
test_data = [
    "i really love my dog,it's so Adorable",
    "my dog loves my pedigree"
]

# Convert test text data to numerical sequences using the pre-trained tokenizer
test_seq = tokenizer.texts_to_sequences(test_data)

print("\nTEST SEQUENCES:")
print(test_seq)
# Note: Words like "really", "Adorable", "pedigree" are NOT in word_index, so they are DROPPED.
# This is a problem! We need OOV handling.


# ════════════════════════════════════════════════════════════════════════════════
# STEP 4: HANDLING OUT-OF-VOCABULARY (OOV) WORDS
# ════════════════════════════════════════════════════════════════════════════════
# WHAT: Use a special token to represent unknown words.
# WHY: Dropping unknown words loses information. OOV tokens preserve sequence structure.
#
# PARAMETER: oov_token="<oov>"
#   - Assigns a special index (usually 1) to all unknown words.
#   - Ensures sequences maintain their length even with unseen words.

sentences = [
    "I love my dog full",
    "I love my cat",
    "you love my dog very much",
    "Do you think my dog is awesome"
]

# Initialize tokenizer with controlled vocabulary size and OOV handling
tokenizer = Tokenizer(
    num_words=100,        # Maximum vocabulary size (top 100 frequent words)
    oov_token="<oov>"     # Special token for out-of-vocabulary words
)

# Train the tokenizer
# NOTE: word_index contains ALL words from training data, but texts_to_sequences() 
# only uses top (num_words-1) frequent words.
tokenizer.fit_on_texts(sentences)

word_index = tokenizer.word_index
print("\nWORD INDEX WITH OOV:")
print(word_index)
# Expected: {'<oov>': 1, 'my': 2, 'dog': 3, 'love': 4, ...}

# Convert text sentences to numerical sequences
sequences = tokenizer.texts_to_sequences(sentences)
print("\nSEQUENCES WITH OOV:")
print(sequences)

# Test on unseen data
test_seq = tokenizer.texts_to_sequences(test_data)
print("\nTEST SEQUENCES WITH OOV:")
print(test_seq)
# Now unknown words become 1 (the <oov> index) instead of being dropped!


# ════════════════════════════════════════════════════════════════════════════════
# STEP 5: PADDING SEQUENCES (PRE & POST)
# ════════════════════════════════════════════════════════════════════════════════
# WHAT: Make all sequences the same length by adding zeros.
# WHY: Neural networks require fixed-size input tensors for batch processing.
#
# PADDING THEORY:
#   - Pre-padding: Adds zeros at the BEGINNING (default).
#   - Post-padding: Adds zeros at the END.
#   - Use post-padding for RNNs/LSTMs to preserve temporal order.

# New corpus with variable-length sentences
sentences = [
    "I love my dog full",
    "I love my cat",
    "you love my dog very much",
    "Do you think my dog is awesome with my bother my dog is happy"
]

# Initialize tokenizer with limited vocabulary and OOV handling
tokenizer = Tokenizer(
    num_words=100,        # Maximum vocabulary size (top 99 frequent words + <oov>)
    oov_token="<oov>"     # Special token for unknown words (assigned index 1)
)

# Train the tokenizer
tokenizer.fit_on_texts(sentences)

word_index = tokenizer.word_index
print("\nWORD INDEX:")
print(word_index)

# Convert to sequences
sequences = tokenizer.texts_to_sequences(sentences)
print("\nSEQUENCES (VARIABLE LENGTH):")
print(sequences)

# Apply padding (default: pre-padding)
padded = pad_sequences(sequences)
print("\nPADDED SEQUENCES (PRE-PADDING):")
print(padded)
# Note: Size is based on the longest sequence. Zeros are added at the START.

# Apply post-padding
padded = pad_sequences(sequences, padding='post')
print("\nPADDED SEQUENCES (POST-PADDING):")
print(padded)
# Zeros are added at the END. Better for LSTMs/GRUs.


# ════════════════════════════════════════════════════════════════════════════════
# STEP 6: TRUNCATION STRATEGIES
# ════════════════════════════════════════════════════════════════════════════════
# WHAT: Control the maximum length and handle sequences that are too long.
# WHY: Very long sequences are computationally expensive. We often need to limit them.
#
# PARAMETERS:
#   - maxlen: Maximum sequence length.
#   - truncating: 'pre' (cut from start) or 'post' (cut from end).

# Convert sequences to 6-element arrays with post-padding
padded = pad_sequences(
    sequences,
    padding='post',   # Add zeros AFTER content
    maxlen=6          # Force length=6 for all sequences
)

print("\nPADDED WITH MAXLEN=6 (POST-PADDING):")
print(padded)
# Example transformation:
# Input sequences: [[2,3], [4,5,6,7,8,9,10]]
# Output padded: [[2 3 0 0 0 0], [4 5 6 7 8 9]]  (last element '10' truncated from end by default)

# Process sequences with strict length control and post-truncation
padded = pad_sequences(
    sequences,
    padding='post',      # Add zeros AFTER content
    maxlen=6,            # Force 6-element sequences
    truncating='post'    # Remove elements from END if over maxlen
)

print("\nPADDED WITH POST-TRUNCATION:")
print(padded)
# Example transformation:
# Input: [[1,2,3,4,5,6,7], [8,9]]
# Output: [[1,2,3,4,5,6], [8,9,0,0,0,0]]
# Truncated: [7] removed from first sequence
# Padded: 4 zeros added to second sequence

"""
# ════════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY & CONCLUSION
# ════════════════════════════════════════════════════════════════════════════════
#
# RECAP:
#   We covered the complete text preprocessing pipeline for deep learning:
#   1. Tokenization: Building a vocabulary and mapping words to integers.
#   2. Sequencing: Converting sentences to lists of integers.
#   3. OOV Handling: Using special tokens for unknown words.
#   4. Padding: Creating uniform-length sequences for batch processing.
#   5. Truncation: Limiting sequence length for efficiency.
#
# KEY TAKEAWAYS:
#   - Tokenizer.fit_on_texts() MUST be called on training data only.
#   - Always use oov_token to handle unseen words in production.
#   - Post-padding is preferred for RNNs/LSTMs (preserves temporal order).
#   - Pre-padding is default but can cause issues with attention mechanisms.
#   - maxlen should be chosen based on dataset statistics (e.g., 95th percentile).
#
# PRACTICAL APPLICATION:
#   This preprocessing is the foundation for:
#   - Sentiment analysis with LSTMs.
#   - Text classification with CNNs.
#   - Sequence-to-sequence models (translation, summarization).
#   - Transformer-based models (BERT, GPT fine-tuning).
#
# NEXT STEPS:
#   - Use these sequences as input to tf.keras.layers.Embedding.
#   - Build an LSTM or GRU model for text classification.
#   - Experiment with different padding strategies and observe performance.
#
# ════════════════════════════════════════════════════════════════════════════════
"""
