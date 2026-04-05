# House Price Prediction (From Scratch)

This project implements Linear Regression from scratch using NumPy, without relying on machine learning libraries such as scikit-learn.

## Overview

The goal of this project is to build a complete machine learning pipeline to predict house prices using the California Housing dataset. The implementation focuses on understanding the mathematical foundations behind linear regression and gradient descent.

## Features

- Data preprocessing:
  - Handling missing values
  - One-hot encoding of categorical variables
- Feature scaling (standardization)
- Train-test split with no data leakage
- Linear Regression implemented from scratch
- Gradient Descent optimization
- Model evaluation using RMSE

## Results

- RMSE: ~74,000  
- Stable convergence of cost during training

## Key Learnings

- Implemented Linear Regression using vectorized NumPy operations
- Gained a strong understanding of gradient descent
- Learned the importance of feature scaling for stable training
- Understood how to properly structure an ML pipeline
- Avoided data leakage by applying preprocessing correctly

## Tech Stack

- Python
- NumPy
- Pandas

## Future Improvements
- Feature engineering
- Regularization techniques (Ridge, Lasso)
- Visualization of training convergence
- Hyperparameter tuning