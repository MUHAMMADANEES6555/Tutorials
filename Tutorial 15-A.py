# Step #1: Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, SimpleRNN

# Step #2: Download Google stock data
df = yf.download('GOOGL', start='2010-01-01', end='2024-01-01')
print(df.head())

# Focus on the Close Price for prediction
data = df['Close'].values.reshape(-1, 1)

# Step #3: Preprocess the Data
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# Split into training (80%) and testing (20%) data
train_size = int(len(scaled_data) * 0.8)
train_data = scaled_data[:train_size]
test_data = scaled_data[train_size:]

# Create sequences
def create_sequences(data, sequence_length):
    X, y = [], []
    for i in range(len(data) - sequence_length):
        X.append(data[i:(i + sequence_length)])
        y.append(data[i + sequence_length])
    return np.array(X), np.array(y)

sequence_length = 60
X_train, y_train = create_sequences(train_data, sequence_length)
X_test, y_test = create_sequences(test_data, sequence_length)

print(f'X_train shape: {X_train.shape}, y_train shape: {y_train.shape}')
print(f'X_test shape: {X_test.shape}, y_test shape: {y_test.shape}')

# Step #4: Build and Compile LSTM and SimpleRNN Models
lstm_model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(sequence_length, 1)),
    LSTM(50, return_sequences=False),
    Dense(25),
    Dense(1)
])
lstm_model.compile(optimizer='adam', loss='mean_squared_error')

rnn_model = Sequential([
    SimpleRNN(50, return_sequences=True, input_shape=(sequence_length, 1)),
    SimpleRNN(50, return_sequences=False),
    Dense(25),
    Dense(1)
])
rnn_model.compile(optimizer='adam', loss='mean_squared_error')

# Step #5: Train Both Models
print("\nTraining LSTM model...")
lstm_history = lstm_model.fit(
    X_train, y_train, batch_size=32, epochs=10, validation_data=(X_test, y_test), verbose=1
)

print("\nTraining SimpleRNN model...")
rnn_history = rnn_model.fit(
    X_train, y_train, batch_size=32, epochs=10, validation_data=(X_test, y_test), verbose=1
)

# Step #6: Evaluate and Visualize Predictions
lstm_pred_scaled = lstm_model.predict(X_test)
rnn_pred_scaled = rnn_model.predict(X_test)

lstm_predictions = scaler.inverse_transform(lstm_pred_scaled)
rnn_predictions = scaler.inverse_transform(rnn_pred_scaled)
y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))

lstm_rmse = np.sqrt(mean_squared_error(y_test_actual, lstm_predictions))
rnn_rmse = np.sqrt(mean_squared_error(y_test_actual, rnn_predictions))

lstm_mae = mean_absolute_error(y_test_actual, lstm_predictions)
rnn_mae = mean_absolute_error(y_test_actual, rnn_predictions)

print("\n--- Model Comparison on Test Set ---")
print(f"LSTM      -> RMSE: ${lstm_rmse:.2f}, MAE: ${lstm_mae:.2f}")
print(f"SimpleRNN -> RMSE: ${rnn_rmse:.2f}, MAE: ${rnn_mae:.2f}")

# Plot predictions and actual prices
plt.figure(figsize=(12, 6))
plt.plot(y_test_actual, label='Actual Price', color='blue')
plt.plot(lstm_predictions, label='LSTM Predicted Price', color='red')
plt.plot(rnn_predictions, label='SimpleRNN Predicted Price', color='green', linestyle='--')
plt.title('Google Stock Price Prediction: LSTM vs SimpleRNN')
plt.xlabel('Days')
plt.ylabel('Price ($)')
plt.legend()
plt.show()

# Optional: Compare validation loss across epochs
plt.figure(figsize=(10, 4))
plt.plot(lstm_history.history['val_loss'], label='LSTM Val Loss', color='red')
plt.plot(rnn_history.history['val_loss'], label='SimpleRNN Val Loss', color='green')
plt.title('Validation Loss per Epoch')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.legend()
plt.show()

# Step #7: Predict Future Prices (Next Day)
last_sequence = scaled_data[-sequence_length:].reshape(1, sequence_length, 1)

lstm_next_scaled = lstm_model.predict(last_sequence)
rnn_next_scaled = rnn_model.predict(last_sequence)

lstm_next_price = scaler.inverse_transform(lstm_next_scaled)[0][0]
rnn_next_price = scaler.inverse_transform(rnn_next_scaled)[0][0]

print(f"\nPredicted next-day Google stock price (LSTM): ${lstm_next_price:.2f}")
print(f"Predicted next-day Google stock price (SimpleRNN): ${rnn_next_price:.2f}")