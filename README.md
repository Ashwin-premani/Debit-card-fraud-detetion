# Credit Card Fraud Detection

This project focuses on building and evaluating machine learning models to detect fraudulent credit card transactions. The primary notebook, `fraud_detection.ipynb`, details the process from data preprocessing to model evaluation.

## Project Workflow

The project follows these key steps:

1.  **Data Loading & Initial Analysis**: The `fraudTrain.csv` dataset is loaded, and an initial analysis is performed to understand its structure, identify missing values, and check the class distribution. The dataset is found to be highly imbalanced.

2.  **Feature Engineering**: To enhance the model's predictive power, several new features are created:
    * Temporal features (`hour`, `day`, `month`, `day_of_week`) are extracted from the transaction timestamp.
    * The cardholder's `age` is calculated from their date of birth.
    * The geographical `distance` between the cardholder and the merchant is calculated using their latitude and longitude.
    * Irrelevant columns such as `cc_num`, `first`, `last`, and `trans_num` are dropped.

3.  **Data Preprocessing**:
    * **Encoding**: Categorical features like `merchant`, `category`, and `job` are converted into numerical values using `LabelEncoder`.
    * **Scaling**: All numerical features are standardized using `StandardScaler` to bring them to a common scale.

4.  **Handling Class Imbalance**:
    * The training data is split from the main dataset.
    * To address the significant class imbalance, the **SMOTE (Synthetic Minority Over-sampling Technique)** is applied to the training set to create a balanced distribution between fraudulent and non-fraudulent transactions.

5.  **Model Training and Evaluation**:
    * Three different classification models are trained on the balanced dataset:
        * Logistic Regression
        * Random Forest Classifier
        * XGBoost Classifier
    * The models are evaluated on the unseen test set using metrics like the ROC AUC score, classification report (precision, recall, F1-score), and confusion matrix.

## Results

The evaluation showed that the **XGBoost Classifier** provided the best performance for detecting fraudulent transactions, achieving a ROC AUC score of approximately **0.998**.

| Model | ROC AUC Score | Accuracy | Fraud Recall |
| :--- | :--- | :--- | :--- |
| **XGBoost** | **0.998** | **100%** | **0.87** |
| Logistic Regression| 0.862 | 95% | 0.77 |
| Random Forest | - | - | - |

*(Note: The Random Forest model training was interrupted during the notebook execution.)*

## How to Run

1.  **Clone the repository.**
2.  **Install dependencies:**
    ```bash
    pip install pandas numpy scikit-learn imblearn xgboost
    ```
3.  **Run the Jupyter Notebook:**
    Open and run the `fraud_detection.ipynb` notebook in a Jupyter environment.
