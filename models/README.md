# AI Football Player Analysis Dashboard

## Overview

This project analyzes football players using Machine Learning.

It uses:

- KNN to recommend similar players.
- Random Forest to classify players into Average, Good, or Elite.
- Streamlit for the interactive dashboard.

## Features

- Search any player
- View player statistics
- Find similar players
- Predict player tier

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

## Train the Models

Run:

```bash
python knn_model.py
python random_forest.py
```

This creates the trained model files inside the `models` folder.

## Run the Dashboard

```bash
streamlit run player_dashboard.py
```