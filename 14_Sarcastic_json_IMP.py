#!/usr/bin/env python
# coding: utf-8

# ================================================================
# EXECUTIVE SUMMARY : NLP Preprocessing for Deep Learning
# ================================================================

# This project demonstrates **NLP preprocessing for deep learning** using TensorFlow/Keras.

# Purpose:
# - To prepare text data (sarcasm headlines) for binary classification.
# - To showcase the full workflow: tokenization, padding, embedding, model building,
#   training, and evaluation.
#
# Why it matters:
# - Text preprocessing is a critical step in NLP pipelines.
# - Recruiters value candidates who can demonstrate end-to-end deep learning workflows,
#   explain preprocessing choices, and interpret model results.

# Techniques highlighted:
# - Tokenization and integer encoding of text.
# - Padding/truncating sequences for uniform input length.
# - Embedding layer for dense word representations.
# - GlobalAveragePooling1D for sequence summarization.
# - Sequential model with dense layers for binary classification.
# - Training/validation split and performance visualization.
#
# ================================================================


# ==== Step 1: Import Libraries ====
# json: to load dataset in JSON format
# numpy: numerical operations
# keras.preprocessing: text tokenization and sequence padding
# tensorflow: deep learning framework
# matplotlib: visualization of training history

import json
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import tensorflow as tf
import matplotlib.pyplot as plt


# ==== Step 2: Load Dataset ====

# The sarcasm dataset is stored in JSON format.
# Each entry contains:
#   - 'headline': the text string
#   - 'is_sarcastic': binary label (0 = not sarcastic, 1 = sarcastic)
with open("sarcasm.json", 'r') as f:
    datastore = json.load(f)


# ==== Step 3: Split Sentences and Labels ====

# Separate text (headlines) and labels into two lists.
# This makes it easier to preprocess text and train the model.

sentences = []
labels = []
for item in datastore:
    sentences.append(item['headline'])       # raw text data
    labels.append(item['is_sarcastic'])      # binary labels

print("Number of sentences:", len(sentences))
print("Number of labels:", len(labels))


# ==== Step 4: Prepare Training and Testing Data ====

# Define constants for preprocessing and model training.
training_size = 20000       # Number of samples for training
vocab_size = 10000          # Vocabulary size (top 10k words retained)
max_length = 32             # Maximum sequence length (longer sentences truncated)
embedding_dim = 16          # Dimension of word embeddings (dense vector space)
trunc_type = 'post'         # Truncate sequences at the end
padding_type = 'post'       # Pad sequences at the end
oov_tok = "<OOV>"           # Token for out-of-vocabulary words
num_epochs = 30             # Number of training epochs

# Split dataset into training and testing sets.
training_sentences = sentences[0:training_size]
testing_sentences = sentences[training_size:]
training_labels = labels[0:training_size]
testing_labels = labels[training_size:]

print("Training dataset size:", len(training_sentences))
print("Testing dataset size:", len(testing_sentences))


# ==== Step 5: Tokenization ====

# Tokenizer converts words into integer indices.
# Important features:
#   - num_words: limits vocabulary size
#   - oov_token: handles unseen words gracefully

tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_tok)
tokenizer.fit_on_texts(training_sentences)   # build word index
word_index = tokenizer.word_index
print("Vocabulary size:", len(word_index))

# Convert text to integer sequences (each word replaced by its index).
training_sequences = tokenizer.texts_to_sequences(training_sentences)
testing_sequences = tokenizer.texts_to_sequences(testing_sentences)


# ==== Step 6: Padding/Truncating ====

# Neural networks require fixed-length input.
# Pad shorter sequences with zeros, truncate longer ones.
# Pad or truncate the training sequences so that each sequence has the same length (max_length)
# padding_type specifies whether padding is added before or after each sequence
# trunc_type specifies whether truncation happens at the beginning or end of each sequence.


training_padded = pad_sequences(training_sequences, maxlen=max_length,
                                padding=padding_type, truncating=trunc_type)
testing_padded = pad_sequences(testing_sequences, maxlen=max_length,
                               padding=padding_type, truncating=trunc_type)

print("Training padded shape:", training_padded.shape)
print("Testing padded shape:", testing_padded.shape)

# Convert labels to numpy arrays for compatibility with TensorFlow.
training_labels = np.array(training_labels)
testing_labels = np.array(testing_labels)


# ==== Step 7: Understanding GlobalAveragePooling1D ====

# This layer averages across the sequence dimension, producing a fixed-size vector.
# It reduces variable-length sequences into a single vector, simplifying data for dense layers.

gap1d_layer = tf.keras.layers.GlobalAveragePooling1D()
sample_array = np.array([[[10,2],[1,3],[1,1]]])
print("Shape of sample_array:", sample_array.shape)
print("Output after GlobalAveragePooling1D:", gap1d_layer(sample_array).numpy())
# Interpretation: Each feature dimension is averaged across the sequence length.


# ==== Step 8: Build Sequential Model ====

# Model architecture:
#   - Embedding: maps words to dense vectors
#   - GlobalAveragePooling1D: averages embeddings across sequence length
#   - Dense hidden layer: learns non-linear combinations of features
#   - Output layer: sigmoid activation for binary classification

model = tf.keras.Sequential([
    # Embedding layer: Converts integer-encoded words to dense vectors
    # vocab_size: Total unique words in vocabulary
    # embedding_dim: Dimension of vector space for word representations
    # input_length: Length of input sequences (after padding)
    tf.keras.layers.Embedding(vocab_size, embedding_dim, input_length=max_length),
    
    # Global average pooling: Reduces sequence dimension by averaging
    # Converts (batch_size, sequence_length, features) to (batch_size, features)
    tf.keras.layers.GlobalAveragePooling1D(),
    
    # Hidden dense layer: 24 units with ReLU activation
    # Learns non-linear combinations of pooled features
    tf.keras.layers.Dense(24, activation='relu'),
    
    # Output layer: Single unit with sigmoid activation
    # Produces probability score (0-1) for binary classification tasks
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.summary()

################### just for understand ###########################################
# ### Use GlobalAveragePooling1D layeer

# GlobalAveragePooling1D simplifies variable-length sequence data into a single fixed-size vector by averaging over the sequence dimension, 
# making it an efficient and straightforward way to summarize sequential information.



# ==== Step 9: Compile Model ====
# Compile with:
#   - Loss: binary crossentropy (for binary classification)
#   - Optimizer: Adam (efficient gradient descent)
#   - Metric: accuracy (easy to interpret performance measure)
model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)


# ==== Step 10: Train Model ====
# Train the model on padded sequences and labels.
# Validation data helps monitor overfitting.
history = model.fit(
    training_padded,
    training_labels,
    epochs=num_epochs,
    validation_data=(testing_padded, testing_labels),
    verbose=2
)


# ==== Step 11: Plot Training History ====
# Plot accuracy and loss curves for training and validation sets.
# These plots help diagnose:
#   - Overfitting (training accuracy >> validation accuracy)
#   - Underfitting (both accuracies low)
#   - Convergence (loss stabilizes)
def plot_graphs(history, string):
    plt.plot(history.history[string])
    plt.plot(history.history['val_'+string])
    plt.xlabel("Epochs")
    plt.ylabel(string)
    plt.legend([string, 'val_'+string])
    plt.show()

plot_graphs(history, "accuracy")
plot_graphs(history, "loss")


# ================================================================
# FINAL SUMMARY
# ================================================================
# - We successfully built a deep learning model to classify sarcasm in headlines.
# - Preprocessing included tokenization, padding, and embedding.
# - GlobalAveragePooling1D simplified sequence data into fixed-size vectors.
# - The model achieved accuracy tracked across training and validation sets.
# - Visualization of accuracy and loss provided insights into model performance.
#

# ================================================================