\# UPI Fraud Detection System



\## Overview



The UPI Fraud Detection System is a machine learning-based project designed to identify potentially fraudulent UPI transactions by analyzing transaction patterns, user behavior, device information, and other risk factors.



The project uses machine learning and deep learning techniques to distinguish between legitimate and suspicious transactions.



\## Key Features



\- Fraud detection using transaction and behavioral data.

\- Data preprocessing and feature engineering.

\- Handling imbalanced datasets.

\- Comparison of multiple machine learning models.

\- Artificial Neural Network (ANN) for fraud prediction.

\- Prediction threshold optimization.

\- Interactive user interface using Streamlit.



\## Technologies Used



\- Python

\- Pandas and NumPy

\- Scikit-learn

\- TensorFlow and Keras

\- XGBoost

\- Matplotlib and Seaborn

\- Streamlit



\## Machine Learning Models



\- Logistic Regression

\- Random Forest

\- XGBoost

\- Balanced XGBoost

\- Artificial Neural Network (ANN)

\- Isolation Forest



\## Model Performance



The ANN model achieved the following results on the synthetic test dataset using a classification threshold of 0.7:



| Metric | Score |

|---|---|

| Accuracy | 88% |

| Fraud Recall | 73% |

| Fraud Precision | 17% |

| Fraud F1-Score | 0.28 |



The project emphasizes fraud recall to reduce missed fraudulent transactions while recognizing the trade-off with false positives.



\## Project Structure



\- `app.py` — Application interface

\- `upi-fraud-detection.ipynb` — Data analysis and model training

\- `preprocessor.pkl` — Saved preprocessing pipeline

\- `upi\_fraud\_ann.keras` — Trained ANN model

\- `config.json` — Configuration settings

\- `README.md` — Project documentation



\## Future Improvements



\- Integration with real-time transaction data.

\- Reduction of false-positive predictions.

\- Model explainability using SHAP.

\- Cloud deployment and continuous model monitoring.



\## Author



\*\*Navneet Patidar\*\*



B.Tech Computer Science and Engineering (Artificial Intelligence and Machine Learning)



Oriental Institute of Science and Technology, Bhopal.



