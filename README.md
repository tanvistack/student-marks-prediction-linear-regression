# Student Marks Prediction Using Linear Regression

## 📌 Project Overview

This project uses **Linear Regression**, a supervised machine learning algorithm, to predict students' exam scores based on the number of hours they study.

The model is trained using a real-world dataset downloaded from Kaggle. Before training, Exploratory Data Analysis (EDA) and data cleaning are performed to understand and prepare the dataset.

## 🎯 Project Objectives

- Understand and analyze student performance data.
- Perform data cleaning and preprocessing.
- Conduct Exploratory Data Analysis (EDA).
- Visualize relationships between study hours and exam scores.
- Train a Linear Regression model.
- Evaluate model performance.
- Predict exam scores based on study hours.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning |

## 📂 Dataset

**Dataset Name:** Student Performance Factors

**Source:** Kaggle

[Download Student Performance Factors Dataset](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors)

The dataset contains student-related information and exam scores.

### Selected Features

- **Independent Variable (X):** Hours_Studied
- **Dependent Variable (Y):** Exam_Score

## 🔄 Project Workflow

1. Import required libraries.
2. Load the Kaggle CSV dataset.
3. Understand the dataset structure.
4. Perform data cleaning.
5. Handle missing values and duplicate records.
6. Perform Exploratory Data Analysis (EDA).
7. Visualize data using graphs.
8. Select input and target features.
9. Split the dataset into training and testing sets.
10. Train the Linear Regression model.
11. Make predictions.
12. Evaluate model performance.

## 📊 Exploratory Data Analysis (EDA)

The following visualizations are used:

- **Histogram:** Understand the distribution of exam scores.
- **Boxplot:** Identify potential outliers.
- **Scatterplot:** Analyze the relationship between study hours and exam scores.
- **Correlation Heatmap:** Understand correlations between numerical features.
- **Actual vs Predicted Plot:** Compare actual and predicted exam scores.

## 🤖 Machine Learning Algorithm

**Linear Regression**

Linear Regression is a supervised machine learning algorithm that predicts continuous numerical values by finding the best-fit straight line between independent and dependent variables.

### Mathematical Equation

y = b₀ + b₁x

Where:

- y = Predicted value
- b₀ = Intercept
- b₁ = Regression coefficient (slope)
- x = Independent variable

## 📈 Model Evaluation

The model is evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

## 📁 Project Structure

```text
Student_Marks_Prediction/
│
├── main.py
├── StudentPerformanceFactors.csv
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd Student_Marks_Prediction
```

### 3. Install required libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

### 4. Run the project

```bash
python main.py
```

## 🔮 Prediction

The trained model accepts study hours as input and predicts the expected exam score.

## 🚀 Future Improvements

- Use multiple independent variables.
- Compare Simple and Multiple Linear Regression.
- Experiment with different regression algorithms.
- Improve feature selection.
- Improve model performance through further experimentation.

## 👩‍💻 Author

**Tanvi**

⭐ If you find this project useful, consider giving it a **star ⭐** on GitHub!

Thank you for visiting! 😊

## 📌 Project Status

In Progress 🚧
