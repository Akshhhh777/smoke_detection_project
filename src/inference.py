import joblib
import numpy as np

# Load trained model
model = joblib.load("models/final_random_forest_model.pkl")

def predict_fire(sensor_data):
    """
    sensor_data: list of 12 values in this order:
    [TemperatureC, Humidity, TVOCppb, eCO2ppm,
     Raw_H2, Raw_Ethanol, PressurehPa,
     PM10, PM25, NC05, NC10, NC25]
    """

    data_array = np.array(sensor_data).reshape(1, -1)
    prediction = model.predict(data_array)[0]

    if prediction == 1:
        return "🔥 Fire Detected!"
    else:
        return "✅ No Fire Detected."


if __name__ == "__main__":
    
    # Example test input (replace with real sensor values)
    sample_input = [
        20.0, 55.0, 0, 400,
        12300, 18500, 939.7,
        0.0, 0.0, 0.0, 0.0, 0.0
    ]

    result = predict_fire(sample_input)
    print("Prediction Result:", result)