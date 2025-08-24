# House Price Prediction with Deep Learning

This project uses a **Neural Network (TensorFlow/Keras)** to predict housing prices in King County, Washington, based on various property features.  

## Dataset
- **Source**: King County Housing dataset (`kc_house_data.csv`)  
- **Size**: 21,597 observations  
- **Features**: Bedrooms, bathrooms, square footage, lot size, floors, waterfront, view, year built, renovated status, location (lat/long), etc.  
- **Target**: `price` (house sale price)  

## Exploratory Data Analysis (EDA)
- Distribution of house prices (skewed with some extreme values).  
- Countplots of features like bedrooms.  
- Correlation analysis shows strong positive correlation between price and:
  - `sqft_living` (0.70)  
  - `grade` (0.66)  
  - `sqft_above` (0.60)  
  - `bathrooms` (0.52)  
- Location (latitude/longitude) visualizations reveal clustering of high-value homes in certain regions.  
- Waterfront properties show significantly higher average prices.  

## Feature Engineering
- Converted `date` column into **year** and **month** features.  
- Dropped irrelevant columns: `id`, `zipcode`.  
- Transformed `yr_renovated` into a binary indicator (renovated or not).  
- Normalized features using **MinMaxScaler** for neural network training.  

## Model Architecture
- **Sequential Neural Network** with multiple dense layers:  
  - 4 hidden layers with 19 neurons each, ReLU activation  
  - Output layer: 1 neuron (regression output)  
- Optimizer: `adam`  
- Loss: `Mean Squared Error (MSE)`  

## Training
- Trained for **400 epochs** with batch size 128.  
- Loss curves showed **no overfitting**.  

## Results
- **Root Mean Squared Error (RMSE)**: ~163,918  
- **Mean Absolute Error (MAE)**: ~101,426  
- Considering average house price (~$540k), predictions are reasonably accurate.  

## Tools & Libraries
- Python 3  
- pandas, numpy  
- matplotlib, seaborn  
- scikit-learn (train_test_split, MinMaxScaler, metrics)  
- TensorFlow/Keras  

## Conclusion
- Neural networks can effectively predict house prices given sufficient data.  
- Location (`lat`, `long`), square footage, and grade are the strongest predictors.  
- Further improvements could include:
  - Adding regularization (Dropout, L2)  
  - Hyperparameter tuning (learning rate, neurons per layer)  
  - Feature engineering with geographic clustering  

---
