import pandas as pd
import numpy as np
from prophet import Prophet
from xgboost import XGBRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_percentage_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler

FEATURE_COLS = ['lag_1', 'lag_7', 'lag_30', 'rolling_mean_4', 'rolling_std_4', 'month']


def add_features(df):
    """Add model features. Each row only uses totals from earlier weeks."""
    df = df.copy()
    previous = df['Total'].shift(1)
    df['lag_1'] = previous
    df['lag_7'] = df['Total'].shift(7)
    df['lag_30'] = df['Total'].shift(30)
    df['rolling_mean_4'] = previous.rolling(window=4).mean()
    df['rolling_std_4'] = previous.rolling(window=4).std()
    df['month'] = df['Date'].dt.month
    return df


class ModelHandler:
    def __init__(self):
        self.best_model = None
        self.best_model_name = ""
        self.best_mape = float('inf')

    def train_arima(self, train_data, test_data):
        try:
            # Simple SARIMA (1,1,1)(1,1,1,7) for weekly/daily seasonality
            model = SARIMAX(train_data['Total'], order=(1,1,1), seasonal_order=(1,1,1,7))
            model_fit = model.fit(disp=False)
            predictions = model_fit.forecast(steps=len(test_data))
            mape = mean_absolute_percentage_error(test_data['Total'], predictions)
            return model_fit, mape
        except Exception as e:
            print(f"ARIMA error: {e}")
            return None, float('inf')

    def train_prophet(self, train_data, test_data):
        try:
            df_prophet = train_data.rename(columns={'Date': 'ds', 'Total': 'y'})
            model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
            model.fit(df_prophet)
            
            future = model.make_future_dataframe(periods=len(test_data), freq='W')
            forecast = model.predict(future)
            predictions = forecast.iloc[-len(test_data):]['yhat']
            
            mape = mean_absolute_percentage_error(test_data['Total'], predictions)
            return model, mape
        except Exception as e:
            print(f"Prophet error: {e}")
            return None, float('inf')

    def _fit_xgboost(self, df):
        model = XGBRegressor(n_estimators=100, learning_rate=0.05, max_depth=5)
        model.fit(df[FEATURE_COLS], df['Total'])
        return model

    def _predict_xgboost(self, model, df, steps):
        """Predict week by week, feeding each prediction into the next week's features."""
        history = df[['Date', 'Total']].reset_index(drop=True)
        predictions = []
        for _ in range(steps):
            next_date = history['Date'].iloc[-1] + pd.Timedelta(weeks=1)
            next_row = pd.DataFrame({'Date': [next_date], 'Total': [0.0]})  # Placeholder total, not used as a feature
            history = pd.concat([history, next_row], ignore_index=True)
            features = add_features(history.tail(31))[FEATURE_COLS].tail(1)
            pred = float(model.predict(features)[0])
            history.loc[len(history) - 1, 'Total'] = pred
            predictions.append(pred)
        return np.array(predictions)

    def train_xgboost(self, train_df, test_df):
        try:
            model = self._fit_xgboost(train_df)
            predictions = self._predict_xgboost(model, train_df, len(test_df))
            mape = mean_absolute_percentage_error(test_df['Total'], predictions)
            return model, mape
        except Exception as e:
            print(f"XGBoost error: {e}")
            return None, float('inf')

    def train_lstm(self, train_data, test_data, look_back=7):
        try:
            tf.keras.utils.set_random_seed(42)  # Same result on every run
            scaler = MinMaxScaler(feature_range=(0, 1))
            scaled_data = scaler.fit_transform(train_data[['Total']].values)
            
            def create_dataset(dataset, look_back=1):
                dataX, dataY = [], []
                for i in range(len(dataset)-look_back-1):
                    a = dataset[i:(i+look_back), 0]
                    dataX.append(a)
                    dataY.append(dataset[i + look_back, 0])
                return np.array(dataX), np.array(dataY)

            X_train, y_train = create_dataset(scaled_data, look_back)
            X_train = np.reshape(X_train, (X_train.shape[0], 1, X_train.shape[1]))

            model = Sequential([
                LSTM(50, input_shape=(1, look_back)),
                Dropout(0.2),
                Dense(1)
            ])
            model.compile(loss='mean_squared_error', optimizer='adam')
            model.fit(X_train, y_train, epochs=20, batch_size=1, verbose=0)

            final_predictions = self._predict_lstm((model, scaler, look_back), train_data, len(test_data))
            mape = mean_absolute_percentage_error(test_data['Total'], final_predictions)
            
            return (model, scaler, look_back), mape
        except Exception as e:
            print(f"LSTM error: {e}")
            return None, float('inf')

    def _predict_lstm(self, bundle, df, steps):
        """Predict week by week, feeding each prediction back in as input."""
        model, scaler, look_back = bundle
        window = scaler.transform(df[['Total']].values)[-look_back:, 0]
        predictions = []
        for _ in range(steps):
            pred = model.predict(window.reshape(1, 1, look_back), verbose=0)[0, 0]
            predictions.append(pred)
            window = np.append(window[1:], pred)
        return scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()

    def forecast_future(self, name, df, steps):
        """Retrain the chosen model on all the data and forecast the next weeks."""
        no_test = df.tail(1)  # The train methods need a test set; its score is ignored here
        if name == 'ARIMA':
            model, _ = self.train_arima(df, no_test)
        elif name == 'Prophet':
            model, _ = self.train_prophet(df, no_test)
        elif name == 'XGBoost':
            model = self._fit_xgboost(df)
        elif name == 'LSTM':
            model, _ = self.train_lstm(df, no_test)
        else:
            raise ValueError(f"Unknown model: {name}")
        if model is None:
            raise RuntimeError(f"{name} could not be retrained on the full data")

        if name == 'ARIMA':
            return np.asarray(model.forecast(steps=steps))
        if name == 'Prophet':
            future = model.make_future_dataframe(periods=steps, freq='W')
            return model.predict(future)['yhat'].tail(steps).to_numpy()
        if name == 'XGBoost':
            return self._predict_xgboost(model, df, steps)
        return self._predict_lstm(model, df, steps)


if __name__ == "__main__":
    # Quick Test Block
    print("--- Running Model Handler Quick Test ---")
    # Create dummy time series data
    dates = pd.date_range(start='2023-01-01', periods=50, freq='W')
    data = pd.DataFrame({
        'Date': dates,
        'Total': [100 + i + (10 if i % 4 == 0 else 0) for i in range(50)]
    })
    
    train = data.iloc[:40]
    test = data.iloc[40:]
    
    handler = ModelHandler()
    
    print("Testing ARIMA...")
    _, arima_mape = handler.train_arima(train, test)
    print(f"ARIMA MAPE: {arima_mape:.4f}")
    
    print("Testing Prophet...")
    _, prophet_mape = handler.train_prophet(train, test)
    print(f"Prophet MAPE: {prophet_mape:.4f}")
    
    print("Testing XGBoost...")
    data_xgb = add_features(data).dropna().reset_index(drop=True)
    train_xgb = data_xgb.iloc[:-5]
    test_xgb = data_xgb.iloc[-5:]
    _, xgb_mape = handler.train_xgboost(train_xgb, test_xgb)
    print(f"XGBoost MAPE: {xgb_mape:.4f}")
    
    print("Testing LSTM...")
    _, lstm_mape = handler.train_lstm(train, test)
    print(f"LSTM MAPE: {lstm_mape:.4f}")
    
    print("--- Test Complete ---")
