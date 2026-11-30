# Muhammad Anees
# 537630

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Embedding, SimpleRNN, Dense, Dropout, TimeDistributed)
from sklearn.preprocessing import LabelEncoder


# 1. CREATING MY OWN DATASET

sentences = [
    "Barack Obama was born in Hawaii",
    "Google is based in Mountain View",
    "Ali lives in Pakistan",
    "Microsoft is a technology company",
    "Imran Khan was born in Lahore",
    "Apple is located in California",
    "Ahmed studies at Oxford University",
    "Pakistan is a beautiful country",
    "Elon Musk works at Tesla",
    "Sara lives in London"]

labels = [
    ["PERSON", "PERSON", "O", "O", "O", "LOCATION"],
    ["ORGANIZATION", "O", "O", "O", "LOCATION", "LOCATION"],
    ["PERSON", "O", "LOCATION"],
    ["ORGANIZATION", "O", "O", "O"],
    ["PERSON", "PERSON", "O", "O", "LOCATION"],
    ["ORGANIZATION", "O", "O", "LOCATION"],
    ["PERSON", "O", "O", "ORGANIZATION", "ORGANIZATION"],
    ["LOCATION", "O", "O", "O"],
    ["PERSON", "PERSON", "O", "ORGANIZATION"],
    ["PERSON", "O", "LOCATION"]]


# 2. CHANGE MODEL PARAMETERS
# Experiment with different values

RNN_UNITS = 128
EPOCHS = 100
LEARNING_RATE = 0.001

# 3. TOKENIZE THE SENTENCES
tokenizer = Tokenizer(lower=True)
tokenizer.fit_on_texts(sentences)
X = tokenizer.texts_to_sequences(sentences)
# Padding input sequences
X = pad_sequences(X, padding='post')


# 4. ENCODE THE LABELS

label_encoder = LabelEncoder()

label_encoder.fit([
    "O",
    "PERSON",
    "LOCATION",
    "ORGANIZATION"])

# Convert labels into integers
y = [
    label_encoder.transform(label)
    for label in labels]

# Padding labels
y = pad_sequences(
    y,
    maxlen=X.shape[1],
    padding='post')

# Add dimension for model output
y = np.expand_dims(y, -1)

# Ignore padding positions during training
sample_weights = (y[:, :, 0] != 0).astype('float32')


# 5. BUILD THE SIMPLE RNN MODEL

model = Sequential()
# Embedding layer
model.add(
    Embedding(
        input_dim=len(tokenizer.word_index) + 1,
        output_dim=50,
        mask_zero=True))

# Simple RNN layer
model.add(
    SimpleRNN(
        units=RNN_UNITS,
        return_sequences=True))

# Dropout
model.add(Dropout(0.1))
# TimeDistributed Dense layer
model.add(
    TimeDistributed(
        Dense(
            len(label_encoder.classes_),
            activation='softmax')))


# 6. COMPILE THE MODEL

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy'])

model.summary()


# 7. TRAIN THE MODEL

history = model.fit(
    np.array(X),
    np.array(y),
    sample_weight=sample_weights,
    epochs=EPOCHS,
    batch_size=2,
    verbose=1)

# 8. VISUALIZE TRAINING RESULTS
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 5))
plt.plot(
    history.history['loss'],
    label='Training Loss')
plt.title('Simple RNN Training Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid()
plt.show()


# 9. TEST MODEL WITH A NEW SENTENCE
test_sentence = "Barack Obama works at Google"
test_words = test_sentence.lower().split()
test_sequence = tokenizer.texts_to_sequences(
    [test_sentence])
test_sequence = pad_sequences(
    test_sequence,
    padding='post',
    maxlen=X.shape[1])


# 10. PREDICT NER LABELS
predictions = model.predict(test_sequence)
predicted_labels = np.argmax(
    predictions[0],
    axis=-1)

decoded_predictions = label_encoder.inverse_transform(
    predicted_labels[:len(test_words)])


# 11. DISPLAY RESULTS

print("\n========== NER PREDICTION RESULTS ==========")
print("Test Sentence:", test_sentence)
for word, label in zip(
    test_words,
    decoded_predictions
):
    print(f"Word: {word} --> Predicted Label: {label}")
print("\n========== TRAINING COMPLETED ==========")
