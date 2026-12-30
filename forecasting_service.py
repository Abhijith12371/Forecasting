import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime, timedelta
import os
from models_handler import ModelHandler, add_features
import warnings

warnings.filterwarnings("ignore")

app = FastAPI(title="Forecasting Service")

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_FILE = "Forecasting Case- Study.xlsx"

FORECAST_WEEKS = 8

def parse_date(value):
    """The file's dates are DD-MM-YYYY. Excel read days 1-12 as MM-DD, so swap those back."""
    if isinstance(value, str):
        return pd.to_datetime(value, format='%d-%m-%Y', errors='coerce')
    return pd.Timestamp(year=value.year, month=value.day, day=value.month)

def preprocess_data(df, state):
    # Filter by state
    df_state = df[df['State'] == state].copy()
    
    # Clean dates
    df_state['Date'] = pd.to_datetime(df_state['Date'].map(parse_date))
    df_state = df_state.dropna(subset=['Date'])
    df_state = df_state.sort_values('Date')
    
    # Resample to weekly to handle missing dates and ensure consistency
    df_state = df_state.set_index('Date').resample('W').agg({'Total': lambda x: x.sum(min_count=1)}).reset_index()
    df_state['Total'] = df_state['Total'].ffill()
    df_state['State'] = state
    
    # Feature Engineering
    df_state = add_features(df_state)
    
    # Drop rows with NaNs from lags
    df_state = df_state.dropna().reset_index(drop=True)
    
    return df_state

@app.get("/")
def read_root():
    return {"message": "Forecasting Service is online"}

@app.get("/states")
def get_states():
    if not os.path.exists(DATA_FILE):
        raise HTTPException(status_code=404, detail="Data file not found")
    df = pd.read_excel(DATA_FILE)
    states = df['State'].unique().tolist()
    return {"states": sorted(states)}

@app.get("/forecast/{state}")
def get_forecast(state: str):
    if not os.path.exists(DATA_FILE):
        raise HTTPException(status_code=404, detail="Data file not found")
    
    try:
        df = pd.read_excel(DATA_FILE)
        df_clean = preprocess_data(df, state)
        
        if len(df_clean) < 10:
            raise HTTPException(status_code=400, detail="Not enough data points for forecasting")
        
        # Train/Test Split
        split_idx = int(len(df_clean) * 0.8)
        train_df = df_clean.iloc[:split_idx]
        test_df = df_clean.iloc[split_idx:]
        
        handler = ModelHandler()
        results = {}
        
        # Train models
        results['ARIMA'] = handler.train_arima(train_df, test_df)[1]
        results['Prophet'] = handler.train_prophet(train_df, test_df)[1]
        results['XGBoost'] = handler.train_xgboost(train_df, test_df)[1]
        results['LSTM'] = handler.train_lstm(train_df, test_df)[1]
        
        # Leave out any model that failed to train
        results = {name: float(mape) for name, mape in results.items() if mape != float('inf')}
        if not results:
            raise RuntimeError("All models failed to train")
        
        # Select Best Model
        best_model_name = min(results, key=results.get)
        best_mape = results[best_model_name]
        
        historical = df_clean[['Date', 'Total']].tail(20).to_dict(orient='records')
        
        # Forecast the next weeks with the best model, retrained on all available data
        predictions = handler.forecast_future(best_model_name, df_clean, FORECAST_WEEKS)
        last_date = df_clean['Date'].max()
        forecast = [
            {"Date": (last_date + timedelta(weeks=i)).strftime('%Y-%m-%d'), "Total": float(value)}
            for i, value in enumerate(predictions, start=1)
        ]
            
        return {
            "state": state,
            "best_model": best_model_name,
            "mape": best_mape,
            "all_metrics": results,
            "historical": historical,
            "forecast": forecast
        }
        
    except Exception as e:
        print(f"Error forecasting for {state}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
