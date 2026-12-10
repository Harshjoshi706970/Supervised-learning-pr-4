# **PR-4: Message Intelligence System – Spam Message Classification**

## **Project Overview**

This project focuses on classifying messages as Spam or Legitimate using Machine Learning classification algorithms. It uses message-related features to identify spam messages and compares the performance of different classification models.

The project implements K-Nearest Neighbors (KNN), Support Vector Machine (SVM), and Naive Bayes classifiers to analyze and predict spam messages.

## **Dataset Description**

The project uses the **Message Intelligence Dataset**, containing 5,200 records and 16 columns.

**Target Variable:** `spam_label`

- `0` – Legitimate Message
- `1` – Spam Message

The dataset contains information related to message characteristics, sender activity, and other message-related attributes.

## **Project Objectives**

- Understand the dataset and perform data preprocessing.
- Handle missing values using KNN Imputation.
- Implement K-Nearest Neighbors classification.
- Analyze the effect of different K values.
- Compare different distance metrics.
- Identify misclassified messages.
- Implement Support Vector Machine with Linear and RBF kernels.
- Analyze margin separation and support vectors.
- Implement Gaussian Naive Bayes classification.
- Understand Bayes' Theorem and conditional probability.
- Compare the performance of all classification models.

## **Machine Learning Algorithms**

### **1. K-Nearest Neighbors (KNN)**

- Implement KNN classification with K=5.
- Experiment with different K values.
- Compare Euclidean, Manhattan, and Minkowski distance metrics.
- Identify incorrectly classified messages.

### **2. Support Vector Machine (SVM)**

- Implement SVM using a Linear kernel.
- Implement SVM using an RBF kernel.
- Analyze margin separation.
- Visualize support vectors using PCA.
- Compare Linear and RBF kernel performance.

### **3. Naive Bayes Classifier**

- Implement Gaussian Naive Bayes.
- Calculate word likelihoods using Laplace smoothing.
- Apply Bayes' Theorem.
- Analyze conditional probabilities.
- Compare theoretical probabilities with model predictions.

## **Model Evaluation Metrics**

The models are evaluated using the following performance metrics:

- Accuracy
- Precision
- Recall
- F1-Score

These metrics help evaluate classification performance and identify the most suitable model for spam detection.

## **Technologies Used**

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook

## **Project Structure**

```
PR-4/
│
├── pr4(5).ipynb
├── Message_Intelligence_Dataset_5200.xlsx
├── saved_pr4_models.pkl
└── README.md
```

## **Installation**

Install the required Python libraries:

```
pip install pandas numpy matplotlib scikit-learn openpyxl joblib jupyter
```

## **How to Run the Project**

1. Clone or download the GitHub repository.
2. Install the required Python libraries.
3. Place the dataset in the project directory.
4. Open Jupyter Notebook.
5. Open `pr4(5).ipynb`.
6. Execute all cells sequentially.
7. Analyze the model evaluation results.

## **Model Saving**

The trained models and supporting preprocessing objects are saved using Joblib in:

```
saved_pr4_models.pkl
```

## **Conclusion**

This project demonstrates the application of different Machine Learning classification algorithms for spam message detection. KNN, SVM, and Naive Bayes are implemented and evaluated using multiple performance metrics.

The comparison helps identify the model that performs better in distinguishing spam messages from legitimate messages.

## **Future Scope**

- Improve classification accuracy through hyperparameter tuning.
- Experiment with additional Machine Learning algorithms.
- Apply advanced Natural Language Processing techniques.
- Develop a user-friendly Streamlit application for spam message prediction.
