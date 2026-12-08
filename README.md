# Marine Species Prediction – Kerala Coast

## Project Overview

This project implements a machine learning-based approach to predict dominant marine species along the Kerala coast using oceanographic and environmental parameters.

The project integrates fisheries landing records with environmental datasets to identify the dominant species group for a given district and month. A modular, end-to-end machine learning pipeline is developed for data preprocessing, feature engineering, model training, hyperparameter optimization and performance evaluation.

## Objectives

- Predict dominant marine species using environmental parameters.
- Develop an end-to-end machine learning pipeline.
- Compare ensemble-based classification algorithms.
- Optimize model performance using Optuna.
- Understand the relationship between oceanographic conditions and fisheries landing patterns.

## Dataset Description

- **Study Area:** Nine coastal districts of Kerala, India
- **Temporal Coverage:** 36 months
- **Original Dataset:** 3,240 records
- **Processed Dataset:** 324 district-month observations
- **Number of Input Features:** 24
- **Problem Type:** Multiclass Classification
- **Target Variable:** Dominant Species

### Target Species

| Species | Number of Observations |
|---|---:|
| Oil Sardine | 151 |
| Mackerel | 64 |
| Penaeid Prawn | 49 |
| Anchovies | 45 |
| Cephalopods | 15 |

### Environmental Parameters

| Category | Parameters |
|---|---|
| Physical | Temperature, Salinity, Eastward and Northward Ocean Currents |
| Chemical | Iron, Nitrate, Dissolved Oxygen, pH, Phosphate, Silicate |
| Biological | Chlorophyll, Net Primary Productivity, Phytoplankton Carbon |
| Temporal | Cyclical Month Encoding |
| Spatial | District |

Landing quantities and original species labels are excluded from the model inputs to prevent target leakage.

## Machine Learning Workflow

```mermaid
flowchart TD
    A[Raw Data] --> B[Data Ingestion]
    B --> C[Data Validation]
    C --> D[Data Preprocessing]
    D --> E[Target Construction]
    E --> F[Feature Engineering]
    F --> G[Chronological Train-Test Split]
    G --> H[Hyperparameter Optimization]
    H --> I[Model Training]
    I --> J[Model Evaluation]
    J --> K[Model Serialization]
