# News Topic Classifier Using BERT

## Objective of the Task

The objective of this project is to build a News Topic Classification system using the **BERT (Bidirectional Encoder Representations from Transformers)** model. The model is fine-tuned on the **AG News dataset** to automatically classify news headlines into one of the following four categories:

- World
- Sports
- Business
- Sci/Tech

The project demonstrates how transformer-based models can be applied to Natural Language Processing (NLP) tasks and deployed using Gradio for real-time predictions.

---

## Methodology / Approach

### 1. Dataset
- Dataset: **AG News Dataset** (Hugging Face Datasets)
- Number of Classes: **4**
- Features:
  - `text`: News headline and description
  - `label`: Category label

### 2. Data Preprocessing
- Loaded the dataset using the Hugging Face `datasets` library.
- Tokenized the text using the **bert-base-uncased** tokenizer.
- Applied:
  - Maximum sequence length: **128**
  - Padding
  - Truncation
- Created smaller training and testing subsets for faster experimentation.

### 3. Model
- Pre-trained Model: **bert-base-uncased**
- Fine-tuned using **AutoModelForSequenceClassification** with **4 output classes**.

### 4. Training
Training was performed using the Hugging Face `Trainer` API with the following configuration:

- Learning Rate: **2e-5**
- Batch Size: **16**
- Epochs: **2**
- Weight Decay: **0.01**

### 5. Evaluation
The model performance was evaluated using:
- Accuracy
- Weighted F1-Score

### 6. Deployment
A simple web interface was created using **Gradio**, allowing users to enter a news headline and receive the predicted news category in real time.

---

## Key Results / Observations

- Successfully fine-tuned the **BERT Base Uncased** model for news topic classification.
- The model learned meaningful contextual representations of news headlines.
- Achieved high classification performance on the AG News dataset.
- Typical evaluation results after training:

| Metric | Value |
|---------|-------|
| Accuracy | ~90–94% |
| Weighted F1-Score | ~90–94% |

- The Gradio interface enables quick and interactive testing of custom news headlines.
- BERT significantly outperforms traditional machine learning methods because it captures contextual meaning rather than relying only on keyword matching.

---

## Technologies Used

- Python
- Hugging Face Transformers
- Hugging Face Datasets
- PyTorch
- Scikit-learn
- Evaluate
- Gradio

---

## Sample Prediction

**Input:**

```
Apple launches a new AI-powered smartphone.
```

**Predicted Category:**

```
Sci/Tech
```

---

## Future Improvements

- Train using the complete AG News dataset.
- Perform hyperparameter tuning for improved accuracy.
- Deploy the application on Hugging Face Spaces or Streamlit Cloud.
- Support multilingual news classification.

- # End-to-End Customer Churn Prediction using Scikit-learn Pipeline API

## Objective of the Task

The objective of this project is to build a reusable and production-ready machine learning pipeline for predicting customer churn using the Telco Customer Churn dataset. The project demonstrates how to automate data preprocessing, model training, hyperparameter tuning, model evaluation, and model export using Scikit-learn's Pipeline API.

The main goals are:
- Build an end-to-end machine learning workflow.
- Automate preprocessing using Scikit-learn Pipeline and ColumnTransformer.
- Compare the performance of Logistic Regression and Random Forest classifiers.
- Optimize model performance using GridSearchCV.
- Save the best-performing model for future predictions using Joblib.

---

## Methodology / Approach

The project follows a complete machine learning workflow:

### 1. Data Loading
- Loaded the Telco Customer Churn dataset into a Pandas DataFrame.

### 2. Data Preprocessing
- Removed the `customerID` column as it does not contribute to prediction.
- Converted the `TotalCharges` column from string to numeric.
- Encoded the target variable (`Churn`) into binary values (Yes = 1, No = 0).

### 3. Feature Engineering
- Identified numerical and categorical features.
- Applied:
  - Median imputation and Standard Scaling to numerical features.
  - Most Frequent imputation and One-Hot Encoding to categorical features.
- Combined preprocessing steps using `ColumnTransformer`.

### 4. Pipeline Construction
Built Scikit-learn Pipelines that integrate:
- Data preprocessing
- Machine learning model

Two models were implemented:
- Logistic Regression
- Random Forest Classifier

### 5. Hyperparameter Tuning
Used `GridSearchCV` with 5-fold cross-validation to determine the optimal hyperparameters for each model.

### 6. Model Evaluation
Evaluated both models using:
- Accuracy Score
- Confusion Matrix
- Classification Report (Precision, Recall, F1-score)

### 7. Model Export
Saved the best-performing pipeline as `churn_pipeline.pkl` using Joblib, making it reusable for deployment and future predictions.

---

## Key Results or Observations

- Successfully developed a complete end-to-end machine learning pipeline.
- Automated preprocessing reduced manual data transformation efforts.
- GridSearchCV improved model performance by selecting the best hyperparameters.
- Random Forest generally achieved higher predictive performance than Logistic Regression on the Telco Customer Churn dataset (exact results may vary depending on the train-test split and parameter selection).
- Exporting the trained pipeline using Joblib enables seamless reuse without repeating preprocessing or retraining.

### Skills Demonstrated
- Data preprocessing using Scikit-learn
- Pipeline API
- ColumnTransformer
- Feature scaling and encoding
- Hyperparameter tuning using GridSearchCV
- Classification model evaluation
- Production-ready machine learning workflow
- Model serialization using Joblib

- # Multimodal Machine Learning – Housing Price Prediction Using Images and Tabular Data

## Objective of the Task

The objective of this project is to develop a multimodal machine learning model capable of predicting housing prices by combining information from two different data sources:

1. **House Images** – Visual features extracted using a Convolutional Neural Network (CNN).
2. **Tabular Data** – Structured house attributes such as the number of bedrooms, bathrooms, and square footage.

The project demonstrates how image-based and structured numerical features can be fused into a single deep learning model to improve house price prediction performance.

---

## Methodology / Approach

### 1. Data Collection
- Imported the housing dataset containing house information and corresponding house images.
- Loaded the CSV file using Pandas.
- Loaded house images using OpenCV.

### 2. Image Preprocessing
- Resized all images to **128 × 128** pixels.
- Normalized pixel values to the range **[0,1]**.
- Converted images into NumPy arrays for model training.

### 3. Tabular Data Preprocessing
- Selected numerical features:
  - Bed
  - Bath
  - Square Footage
- Applied **StandardScaler** to normalize numerical values.
- Excluded categorical features (street and city) or encoded them if required.

### 4. Data Splitting
- Split both image data and tabular data into training and testing sets using an 80:20 ratio.

### 5. CNN Feature Extraction
A Convolutional Neural Network (CNN) was built consisting of:
- Conv2D layers
- MaxPooling layers
- Flatten layer
- Dense layers

The CNN extracts high-level visual features from house images.

### 6. Tabular Feature Network
A fully connected neural network processes the numerical housing features through multiple Dense layers.

### 7. Feature Fusion
The extracted image features and tabular features are concatenated using a **Concatenate** layer to create a unified feature representation.

### 8. Regression Model
The fused features are passed through additional Dense layers with Dropout regularization to predict the house price.

### 9. Model Evaluation
The model performance is evaluated using:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

### 10. Model Saving
- Saved the trained multimodal model as:
  - `multimodal_house_price.keras`
- Saved the fitted StandardScaler using Joblib.

---

## Key Results or Observations

- Successfully implemented a multimodal deep learning architecture that combines image and structured data.
- House images were processed using a Convolutional Neural Network to learn visual representations.
- Numerical housing features were standardized before training.
- Image and tabular features were fused into a single regression model.
- The model predicts continuous house prices using a deep neural network.
- Performance was evaluated using MAE and RMSE, providing quantitative measures of prediction accuracy.
- The trained model and preprocessing scaler were saved for future inference and deployment.

---

## Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Joblib

---

## Skills Gained

- Multimodal Machine Learning
- Convolutional Neural Networks (CNN)
- Image Preprocessing
- Feature Fusion
- Deep Learning Regression
- Data Preprocessing
- Model Evaluation
- TensorFlow/Keras Model Development
- Computer Vision
