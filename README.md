<h1>Credit Card Fraud Detection Using Machine Learning</h1>
A machine learning project that identifies potentially fraudulent credit card transactions using Logistic Regression. The notebook explores transaction data, handles class imbalance through under-sampling, and evaluates the trained model on training and testing datasets.

Project Overview
Credit card fraud detection is a binary classification problem: each transaction is classified as either legitimate or fraudulent.

This project uses a credit card transaction dataset and the Class column as the target:

0 — Legitimate transaction
1 — Fraudulent transaction
Because the dataset contains an imbalanced distribution of legitimate and fraudulent transactions, the notebook creates a more balanced sample before training the model.

Workflow
Import dependencies — Load Pandas, NumPy, Matplotlib, and the required Scikit-learn utilities.
Load the dataset — Read creditcard.csv into a Pandas DataFrame.
Explore the data — Inspect the first rows, dataset information, missing values, and class distribution.
Separate transaction classes — Create separate DataFrames for legitimate and fraudulent transactions.
Analyze transaction amounts — Review descriptive statistics for the Amount column and compare class-wise feature means.
Handle class imbalance with under-sampling — Randomly select 492 legitimate transactions and combine them with all fraudulent transactions to create a balanced sample dataset.
Prepare features and target — Use all columns except Class as input features (X) and Class as the target (Y).
Split the data — Create training and testing sets using an 80:20 split, stratified by the target class, with random_state=2.
Train the model — Fit a Scikit-learn LogisticRegression classifier.
Evaluate the model — Calculate accuracy on both the training and testing sets.
Technologies and Libraries
Python — Programming language
Pandas — Data loading, cleaning, filtering, and analysis
NumPy — Numerical computing library (imported in the notebook)
Matplotlib — Plotting library (imported in the notebook)
Scikit-learn — Dataset splitting, Logistic Regression, and accuracy evaluation
Logistic Regression — Binary classification algorithm
Google Colab / Jupyter Notebook — Notebook environment
Repository Structure
.
├── CREDITCARDFRAUDDETECTION.ipynb   # Credit card fraud detection notebook
├── creditcard.csv                   # Dataset (add separately)
└── README.md                         # Project documentation
Dataset
The notebook expects a file named creditcard.csv and loads it using:

ccdata = pd.read_csv('/content/creditcard.csv')
The dataset must include a Class column, where 0 represents a legitimate transaction and 1 represents a fraudulent transaction. The notebook also analyzes the Amount column and uses the remaining columns as model features.

Important: The dataset is not included in the notebook. Obtain the dataset from an authorized source and place it in your project directory. If you run the notebook locally, update the file path to:

ccdata = pd.read_csv('creditcard.csv')
If using Google Colab, upload creditcard.csv to the runtime at /content/creditcard.csv.

Under-Sampling: Handling Class Imbalance
The notebook addresses the imbalance between legitimate and fraudulent transactions using under-sampling:

legit_sample = legit.sample(n=492)
new = pd.concat([legit_sample, fraud], axis=0)
This selects 492 legitimate transactions at random and combines them with the fraudulent transactions. The resulting sample is used for model training and evaluation.

Under-sampling makes the classes more balanced for this experiment, but it also removes many legitimate examples from the original dataset. As a result, performance on this balanced sample may not reflect performance on real-world transaction streams, where fraud is typically much less common.

Model Training
The target and input features are prepared as follows:

X = new.drop(columns='Class', axis=1)
Y = new['Class']
The notebook splits the data using:

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=0.2,
    stratify=Y,
    random_state=2
)
It then trains Logistic Regression:

m = LogisticRegression()
m.fit(X_train, Y_train)
Model Evaluation
The notebook calculates accuracy on both training and testing data using Scikit-learn's accuracy_score:

X_train_prediction = m.predict(X_train)
training_data_accuracy = accuracy_score(X_train_prediction, Y_train)

X_test_prediction = m.predict(X_test)
test_data_accuracy = accuracy_score(X_test_prediction, Y_test)
Run the notebook to see the actual accuracy values. This README does not state a numerical result because the notebook source does not contain a recorded output value.

Evaluation note: Accuracy alone can be misleading for fraud detection, especially with imbalanced data. Useful next evaluation metrics include precision, recall, F1-score, and a confusion matrix. In particular, recall for the fraud class helps show how many fraudulent transactions are detected.

Installation and Setup
1. Clone the repository
git clone https://github.com/Imad-Aiman/Credit-Card-Fraud-Detection cd CREDITCARDFRAUDDETECTION
2. Install the dependencies
pip install pandas numpy matplotlib scikit-learn jupyter
3. Add the dataset
Place creditcard.csv in the project directory. For Google Colab, upload it to /content/creditcard.csv.

4. Open and run the notebook
Open CREDITCARDFRAUDDETECTION.ipynb in Jupyter Notebook or Google Colab and execute the cells in order.

Limitations
The notebook uses under-sampling, so many legitimate transactions are excluded from the training sample.
Accuracy is the only evaluation metric currently calculated in the notebook.
The notebook does not include hyperparameter tuning or cross-validation.
The notebook does not save the trained model for later reuse.
The dataset must be obtained and supplied separately.
Results on the balanced sample may not represent performance on naturally imbalanced real-world transaction data.
Future Improvements
Add a confusion matrix, precision, recall, and F1-score.
Evaluate the model on a test set that retains the original class distribution.
Compare under-sampling with over-sampling methods such as SMOTE.
Try other classification algorithms and compare their results.
Perform hyperparameter tuning and cross-validation.
Save the trained model using joblib so it can be reused without retraining.
Build a simple interface using Streamlit or Flask to test transaction records.

Author
Imad Aiman

GitHub: Imad-Aiman

If you find this project useful, feel free to explore the notebook and suggest improvements.




