import pandas as pd
import numpy as np
import pmdarima as pm
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
from sklearn.metrics import mean_absolute_error, mean_squared_error

class TimeSeriesForecaster:
    def __init__(self, filepath, ticker):
        self.path = filepath
        self.ticker = ticker
        self.df = None
        self.scaler = MinMaxScaler()
        self.model_arima = None
        self.model_lstm = None

    def load_and_split(self):
        try:
            full_df = pd.read_csv(self.path, parse_dates=['Date'])
            self.df = full_df[full_df['Ticker'] == self.ticker].sort_values('Date').set_index('Date')
            
        
            self.train = self.df[self.df.index < '2025-01-01']
            self.test = self.df[self.df.index >= '2025-01-01']
            
            self.train_scaled = self.scaler.fit_transform(self.train[['Close']])
            self.test_scaled = self.scaler.transform(self.test[['Close']])
        except Exception as e:
            print(f'this exception occured {e}')
            raise

    def fit_arima(self):
        try:
            print(f"Fitting ARIMA for {self.ticker}...")
            self.model_arima = pm.auto_arima(self.train['Close'], seasonal=False, stepwise=True, trace=True)
            return self.model_arima.predict(n_periods=len(self.test))
        except Exception as e:
            print(f'this exception occured {e}')
            raise

    def fit_lstm(self, window=60, epochs=20):
        try:
            def create_seq(data):
                X, y = [], []
                for i in range(len(data) - window):
                    X.append(data[i:i+window])
                    y.append(data[i+window])
                return np.array(X), np.array(y)

            X_train, y_train = create_seq(self.train_scaled)
            
            combined = np.concatenate([self.train_scaled[-window:], self.test_scaled])
            X_test, y_test = create_seq(combined)

            self.model_lstm = Sequential([
                Input(shape=(window, 1)),
                LSTM(50, return_sequences=False),
                Dense(1)
            ])
            self.model_lstm.compile(optimizer='adam', loss='mse')
            self.model_lstm.fit(X_train, y_train, epochs=epochs, batch_size=32, verbose=0)
            
            preds = self.model_lstm.predict(X_test)
            return self.scaler.inverse_transform(preds)
        except Exception as e:
                print(f'this exception occured {e}')
                raise

    def evaluate(self, actual, pred):
        
        y_true = np.array(actual).flatten()
        y_pred = np.array(pred).flatten()
        
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        
        return {"MAE": mae, "RMSE": rmse, "MAPE": mape}