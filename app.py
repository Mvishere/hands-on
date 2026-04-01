from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
from typing import List
from sklearn.ensemble import RandomForestRegressor
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

app = FastAPI(title="California Housing Price Prediction API")

# Train model on startup
print("Training model on startup...")
housing_data = fetch_california_housing()
df_features = housing_data.data
df_target = housing_data.target

# Split and scale
X_train, X_test, y_train, y_test = train_test_split(df_features, df_target, test_size=0.2, random_state=42)

# Create scaler and fit
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Random Forest model
model = RandomForestRegressor(n_estimators=100, max_depth=20, min_samples_split=5, min_samples_leaf=2, random_state=42)
model.fit(X_train_scaled, y_train)

# Calculate R² score for health check
from sklearn.metrics import r2_score
y_pred = model.predict(X_test_scaled)
model_r2_score = r2_score(y_test, y_pred)

print(f"Model trained successfully! R² Score: {model_r2_score:.4f}")


class PredictionRequest(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float


class PredictionResponse(BaseModel):
    prediction: float
    unit: str = "Housing Price (in hundreds of thousands USD)"


@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model": "Random Forest Regressor",
        "model_r2_score": round(model_r2_score, 4),
        "features": 8,
        "version": "1.0"
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """Make a prediction for California housing price"""
    try:
        # Prepare features in the correct order
        features = np.array([
            request.MedInc,
            request.HouseAge,
            request.AveRooms,
            request.AveBedrms,
            request.Population,
            request.AveOccup,
            request.Latitude,
            request.Longitude
        ]).reshape(1, -1)
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        
        return PredictionResponse(prediction=round(float(prediction), 4))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid input: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
