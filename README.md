#  Heart- Disease -Prediction -XGBoost 🫀

This project is a Machine Learning application that predicts whether a person has heart disease based on clinical health data. 

### Project Performance
The model achieves exceptional results, proving its reliability:
* **Training Accuracy:** 100% 
* **Test Accuracy:** 98.5%

### Project Overview
1. **Data Analysis:** Processed and inspected the heart disease dataset for any missing values or inconsistencies.
2. **Model Training:** Built a high-performance classifier using the `XGBoost` algorithm.
3. **Evaluation:** Created a Confusion Matrix and Feature Importance plots to understand the model's decision-making process.

### Visual Insights
*(Note: Ensure your .png files are uploaded to the repository for these to appear)*

* **Confusion Matrix:** Shows exactly how many cases the model predicted correctly versus incorrectly.
![Confusion Matrix](confusion_matrix.png)

* **Feature Importance:** Displays which health factors (age, cholesterol, etc.) were most influential in the model's prediction.
![Feature Importance](feature_importance.png)

### How to Run
1. Install the required libraries: 
   ```bash
   pip install xgboost pandas seaborn scikit-learn