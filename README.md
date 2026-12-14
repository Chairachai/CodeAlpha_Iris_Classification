# CodeAlpha - Iris Flower Classification

## Objective
Build a complete Iris species classifier that predicts Setosa, Versicolor, or Virginica from four flower measurements:
- Sepal length
- Sepal width
- Petal length
- Petal width

The project uses a polished botanical theme, a structured console report, and presentation-ready visualizations.

## Tools and libraries
Python, Pandas, Matplotlib, Seaborn, Scikit-learn, and Joblib.

## Dataset
The script uses the built-in Iris dataset from `sklearn.datasets.load_iris`, so no separate download is required.

## Setup in VS Code
1. Open this folder in VS Code.
2. Create and activate a virtual environment:
   - Windows PowerShell: `python -m venv venv` then `.\venv\Scripts\Activate.ps1`
   - Windows Command Prompt: `python -m venv venv` then `venv\Scripts\activate`
3. Install dependencies: `pip install -r requirements.txt`
4. Run the project: `python iris_classification.py`

## Custom prediction
Use all four optional arguments to predict a flower with your own measurements:

```powershell
python iris_classification.py --sepal-length 5.1 --sepal-width 3.5 --petal-length 1.4 --petal-width 0.2
```

If no custom values are supplied, the script uses a Setosa example flower.

## Workflow
1. Load and summarize the 150-row Iris dataset.
2. Display the species balance, pairplot, and feature-correlation overview.
3. Split the data into stratified training and testing sets.
4. Scale features and train a Logistic Regression pipeline.
5. Evaluate accuracy and per-species classification performance.
6. Visualize prediction confidence and save the trained model.

## Outputs
The `outputs` folder contains:
- `pairplot.png`
- `dataset_overview.png`
- `confusion_matrix.png`
- `prediction_confidence.png`
- `iris_classification_model.joblib`

## Verified result
The default random split produced **93.33% test accuracy** on a recent run: 28 of 30 test flowers were classified correctly. The model is retrained each time, so library versions or environment changes may produce slightly different results.
