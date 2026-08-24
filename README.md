# World Development Clustering

## Project Overview

This project applies unsupervised machine learning techniques to
group countries based on their development indicators.

## Models Used

- K-Means Clustering
- Hierarchical Clustering
- DBSCAN

## Final Model

DBSCAN was selected as the final model based on the highest
Silhouette Score.

- DBSCAN Silhouette Score: 0.7786
- EPS: 0.5
- Minimum Samples: 5
- Number of Clusters: 33

## Features

The model uses 17 development indicators including:

- Birth Rate
- Energy Usage
- Infant Mortality Rate
- Life Expectancy
- Population
- CO2 Emissions
- Health Expenditure
- Internet Usage
- Mobile Phone Usage
- and other development indicators

## Deployment

The final model was deployed using Streamlit.

## Files

- `app.py` – Streamlit application
- `World_Development_Clustering.ipynb` – Jupyter Notebook
- `World_Development_Clustering_Presentation.pptx` – Project presentation