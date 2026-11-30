
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, SimpleRNN, Dense,
    Flatten, RepeatVector
)

# =====================================================
# TASK 1: CREATE YOUR OWN ENGLISH-URDU DATASET
# =====================================================

english_sentences = [
    "hello",
    "how are you",
    "i am fine",
    "thank you",
    "what is your name",
    "my name is ali",
    "where are you going",
    "i love programming",
    "good morning",
    "good night",
    "how old are you",
    "i am a student",
    "this is my book",
    "i like reading",
    "what are you doing",
    "i am learning python",
    "the weather is nice",
    "please help me",
    "welcome to pakistan",
    "i love my country"
]

urdu_sentences = [
    "سلام",
    "آپ کیسے ہیں",
    "میں ٹھیک ہوں",
    "آپ کا شکریہ",
    "آپ کا نام کیا ہے",
    "میرا نام علی ہے",
    "آپ کہاں جا رہے ہیں",
    "مجھے پروگرامنگ پسند ہے",
    "صبح بخیر",
    "شب بخیر",
    "آپ کی عمر کیا ہے",
    "میں ایک طالب علم ہوں",
    "یہ میری کتاب ہے",
    "مجھے پڑھنا پسند ہے",
    "آپ کیا کر رہے ہیں",
    "میں پائتھن سیکھ رہا ہوں",
    "موسم اچھا ہے",
    "براہ کرم میری مدد کریں",
    "پاکستان میں خوش آمدید",
    "مجھے اپنے ملک سے محبت ہے"
]

# Add start and end tokens to Urdu sentences
urdu_sentences = [
    "startseq " + sentence + " endseq"
    for sentence in urdu_sentences
]


# =====================================================
# TASK 2: CHANGE UNITS, EPOCHS AND LEARNING RATE
# =====================================================

# Change these values for experimentation

RNN_UNITS = 128
EPOCHS = 200
LEARNING_RATE = 0.001
EMBEDDING_DIM = 128

# Examples of experiments:
# RNN_UNITS = 64
# EPOCHS = 100
# LEARNING_RATE = 0.01

# RNN_UNITS = 256
# EPOCHS = 300
# LEARNING_RATE = 0.0005


# =====================================================
# PREPARE DATA
# =====================================================

tokenizer_en = tf.keras.preprocessing.text.Tokenizer(
    filters=''
)

tokenizer_ur = tf.keras.preprocessing.text.Tokenizer(
    filters=''
)

tokenizer_en.fit_on_texts(english_sentences)
tokenizer_ur.fit_on_texts(urdu_sentences)

X = tokenizer_en.texts_to_sequences(english_sentences)
y = tokenizer_ur.texts_to_sequences(urdu_sentences)

vocab_size_en = len(tokenizer_en.word_index) + 1
vocab_size_ur = len(tokenizer_ur.word_index) + 1

max_len_en = max(len(seq) for seq in X)
max_len_ur = max(len(seq) for seq in y)

X_pad = pad_sequences(
    X, maxlen=max_len_en, padding='post'
)

y_pad = pad_sequences(
    y, maxlen=max_len_ur, padding='post'
)

# Shift decoder input and output
decoder_input_data = y_pad[:, :-1]
decoder_target_data = y_pad[:, 1:]

print("English Vocabulary:", vocab_size_en)
print("Urdu Vocabulary:", vocab_size_ur)


# =====================================================
# BUILD ENCODER-DECODER SIMPLE RNN MODEL
# =====================================================

# Encoder
encoder_inputs = Input(shape=(max_len_en,))

encoder_embedding_layer = Embedding(
    vocab_size_en,
    EMBEDDING_DIM,
    mask_zero=True
)

encoder_embedding = encoder_embedding_layer(
    encoder_inputs
)

encoder_rnn = SimpleRNN(
    RNN_UNITS,
    return_state=True
)

encoder_output, encoder_state = encoder_rnn(
    encoder_embedding
)


# Decoder
decoder_inputs = Input(
    shape=(max_len_ur - 1,)
)

decoder_embedding_layer = Embedding(
    vocab_size_ur,
    EMBEDDING_DIM,
    mask_zero=True
)

decoder_embedding = decoder_embedding_layer(
    decoder_inputs
)

decoder_rnn = SimpleRNN(
    RNN_UNITS,
    return_sequences=True,
    return_state=True
)

decoder_output, decoder_state = decoder_rnn(
    decoder_embedding,
    initial_state=encoder_state
)

decoder_dense = Dense(
    vocab_size_ur,
    activation='softmax'
)

decoder_output = decoder_dense(decoder_output)


# Create model
model = Model(
    [encoder_inputs, decoder_inputs],
    decoder_output
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()


# =====================================================
# TRAIN TRANSLATION MODEL
# =====================================================

# Ignore padding positions in loss
sample_weights = (
    decoder_target_data != 0
).astype('float32')

history = model.fit(
    [X_pad, decoder_input_data],
    np.expand_dims(decoder_target_data, -1),
    sample_weight=sample_weights,
    epochs=EPOCHS,
    batch_size=2,
    verbose=1
)


# =====================================================
# VISUALIZE TRAINING RESULTS
# =====================================================

plt.figure(figsize=(10, 5))

plt.plot(
    history.history['loss'],
    label='Training Loss'
)

plt.plot(
    history.history['accuracy'],
    label='Training Accuracy'
)

plt.title('SimpleRNN Training Performance')
plt.xlabel('Epochs')
plt.ylabel('Value')
plt.legend()
plt.grid()
plt.show()


# =====================================================
# TRANSLATION INFERENCE MODEL
# =====================================================

encoder_model = Model(
    encoder_inputs,
    encoder_state
)

decoder_token = Input(shape=(1,))
decoder_state_input = Input(shape=(RNN_UNITS,))

decoder_emb = decoder_embedding_layer(decoder_token)

decoder_out, decoder_state_new = decoder_rnn(
    decoder_emb,
    initial_state=decoder_state_input
)

decoder_probs = decoder_dense(decoder_out)

decoder_model = Model(
    [decoder_token, decoder_state_input],
    [decoder_probs, decoder_state_new]
)


# =====================================================
# GENERATE URDU TRANSLATIONS
# =====================================================

def translate(sentence):

    sequence = tokenizer_en.texts_to_sequences(
        [sentence.lower()]
    )

    sequence = pad_sequences(
        sequence,
        maxlen=max_len_en,
        padding='post'
    )

    state = encoder_model.predict(
        sequence,
        verbose=0
    )

    start_token = tokenizer_ur.word_index['startseq']
    end_token = tokenizer_ur.word_index['endseq']

    target = np.array([[start_token]])

    translated_words = []

    for _ in range(max_len_ur):

        output, state = decoder_model.predict(
            [target, state],
            verbose=0
        )

        predicted_id = int(
            np.argmax(output[0, 0, :])
        )

        if predicted_id == end_token or predicted_id == 0:
            break

        word = tokenizer_ur.index_word.get(
            predicted_id, ''
        )

        translated_words.append(word)

        target = np.array([[predicted_id]])

    return ' '.join(translated_words)


# Test translations
print("\n========== ENGLISH TO URDU TRANSLATION ==========")

test_sentences = [
    "hello",
    "how are you",
    "i love programming",
    "good morning",
    "my name is ali"
]

for sentence in test_sentences:

    result = translate(sentence)

    print("\nEnglish:", sentence)
    print("Urdu:", result)


# =====================================================
# TASK 3: ONE-TO-MANY SIMPLE RNN
# BABY NAME GENERATION
# =====================================================

print("\n========== BABY NAME GENERATION ==========")

baby_names = [
    "ali", "ahmed", "hamza", "hassan",
    "hussain", "usman", "umar", "bilal",
    "abdullah", "ibrahim", "zain", "saad",
    "ayesha", "fatima", "maryam", "zainab",
    "hira", "sana", "amna", "noor",
    "eman", "laiba", "alina", "maham",
    "danish", "ahsan", "faizan", "talha",
    "arsalan", "imran", "sara", "isha"
]

# Character vocabulary
all_chars = sorted(
    set(''.join(baby_names) + '\n')
)

char_to_index = {
    char: i + 1
    for i, char in enumerate(all_chars)
}

index_to_char = {
    i: char
    for char, i in char_to_index.items()
}

char_vocab_size = len(char_to_index) + 1

max_name_len = max(
    len(name) for name in baby_names
)

# Prepare one-to-many training data
baby_X = []
baby_y = []

for name in baby_names:

    # Input: first character
    first_char = char_to_index[name[0]]

    # Output: remaining characters and end token
    remaining_chars = [
        char_to_index[c] for c in name[1:]
    ]

    remaining_chars.append(
        char_to_index['\n']
    )

    baby_X.append([first_char])
    baby_y.append(remaining_chars)

baby_X = np.array(baby_X)

baby_y = pad_sequences(
    baby_y,
    maxlen=max_name_len,
    padding='post'
)

# Ignore padding in loss
baby_weights = (
    baby_y != 0
).astype('float32')


# =====================================================
# BUILD ONE-TO-MANY SIMPLE RNN
# =====================================================

baby_input = Input(shape=(1,))

baby_embedding = Embedding(
    char_vocab_size,
    64
)(baby_input)

# Convert one input into multiple time steps
baby_flatten = Flatten()(baby_embedding)

baby_repeat = RepeatVector(
    max_name_len
)(baby_flatten)

baby_rnn = SimpleRNN(
    128,
    return_sequences=True
)(baby_repeat)

baby_output = Dense(
    char_vocab_size,
    activation='softmax'
)(baby_rnn)

baby_model = Model(
    baby_input,
    baby_output
)

baby_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

baby_model.summary()


# =====================================================
# TRAIN BABY NAME GENERATION MODEL
# =====================================================

baby_history = baby_model.fit(
    baby_X,
    np.expand_dims(baby_y, -1),
    sample_weight=baby_weights,
    epochs=300,
    batch_size=4,
    verbose=1
)


# =====================================================
# GENERATE BABY NAMES
# =====================================================

def generate_baby_name(first_letter):

    if first_letter.lower() not in char_to_index:
        return "Character not found in vocabulary"

    input_char = np.array([[
        char_to_index[first_letter.lower()]
    ]])

    predictions = baby_model.predict(
        input_char,
        verbose=0
    )

    generated_name = first_letter.lower()

    for prediction in predictions[0]:

        predicted_id = int(
            np.argmax(prediction)
        )

        if predicted_id == 0:
            break

        predicted_char = index_to_char.get(
            predicted_id, ''
        )

        if predicted_char == '\n':
            break

        generated_name += predicted_char

    return generated_name.capitalize()


# Test baby name generation
print("\nGenerated Baby Names:")

for letter in ['a', 'm', 'h', 'z', 's']:

    name = generate_baby_name(letter)

    print("Starting Letter:", letter, "->", name)


# =====================================================
# BABY NAME MODEL LOSS GRAPH
# =====================================================

plt.figure(figsize=(10, 5))

plt.plot(
    baby_history.history['loss'],
    label='Baby Name Training Loss'
)

plt.title('One-to-Many SimpleRNN Training')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid()
plt.show()

print("\n========== PROGRAM COMPLETED ==========")