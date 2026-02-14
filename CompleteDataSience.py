import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression
from flask import Flask, request, jsonify

# ==========================================
# STAGE 1: THE FACTORY (Train the Model)
# ==========================================
def train_and_save_model():
    print("Factory: Training the model...")
    # 1. Create dummy data
    data = {'Size': [500, 700, 1000, 1200, 1500], 'Price': [50, 70, 100, 120, 150]}
    df = pd.DataFrame(data)

    # 2. Train the model
    X = df[['Size']]
    y = df['Price']
    model = LinearRegression().fit(X, y)

    # 3. Save it to a file
    with open('model.pkl', 'wb') as file:
        pickle.dump(model, file)
    print("Factory: Model saved as model.pkl")

# ==========================================
# STAGE 2: THE STORE (The Web API)
# ==========================================
app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    # Load the model inside the function or at the top of the app
    with open('model.pkl', 'rb') as file:
        loaded_model = pickle.load(file)
    
    # Get the user's input (e.g., {"size": 1100})
    user_data = request.json
    prediction = loaded_model.predict([[user_data['size']]])
    
    return jsonify({
        'input_size': user_data['size'],
        'predicted_price': round(float(prediction[0]), 2)
    })

# ==========================================
# EXECUTION: Run both parts
# ==========================================
if __name__ == '__main__':
    # First, we build the brain...
    train_and_save_model()
    
    # Then, we open the shop!
    print("Store: Starting the API server at http://127.0.0.1:5000")
    app.run(port=5000, debug=False)