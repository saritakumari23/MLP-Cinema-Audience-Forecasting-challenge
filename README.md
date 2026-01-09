# Cinema Audience Forecasting Challenge

## Problem Overview

This project solves a **time-series forecasting problem** focused on predicting cinema audience attendance. The challenge involves forecasting daily audience counts for theaters using historical booking data from two separate platforms:

- **BookNow**: An online booking and aggregation platform where users can search theaters and book tickets in advance
- **CinePOS**: A point-of-sale (POS) system installed at theaters that tracks on-site ticket sales

## Dataset Description

The project uses the following data files:

### Core Data Files
- `cinePOS_theaters.csv` – CinePOS theater information (location, coordinates, theater details)
- `booknow_theaters.csv` – BookNow theater information
- `movie_theater_id_relation.csv` – Mapping between BookNow and CinePOS theater IDs
- `cinePOS_booking.csv` – CinePOS booking transactions
- `booknow_booking.csv` – BookNow booking transactions
- `booknow_visits.csv` – Daily audience counts (target variable for prediction)
- `date_info.csv` – Calendar information (holidays, special dates)
- `sample_submission.csv` – Submission format (ID = book_theater_id + show_date, audience_count)

## Project Structure

```
MLP-proj/
│
├── MLP.ipynb                    # Main notebook with complete solution
├── Input_Data/                  # Data directory
│   ├── booknow_booking.csv
│   ├── booknow_theaters.csv
│   ├── booknow_visits.csv
│   ├── cinePOS_booking.csv
│   ├── cinePOS_theaters.csv
│   ├── date_info.csv
│   ├── movie_theater_id_relation.csv
│   └── sample_submission.csv
└── README.md                    # This file
```

## Solution Approach

### 1. Data Loading & Exploration
- Loaded and merged data from multiple sources
- Performed exploratory data analysis to understand patterns and data quality
- Identified missing data challenges (82% missing coordinates, 62% missing theater IDs)

### 2. Data Preprocessing
- Handled missing values using median imputation for coordinates
- Converted datetime columns to proper format
- Merged theater information from both platforms using the mapping file
- Cleaned and standardized data formats

### 3. Feature Engineering

#### Temporal Features
- **Basic temporal**: year, month, day, day_of_week, quarter
- **Cyclical encoding**: sin/cos transformations for month and day to capture cyclical patterns
- **Weekend indicator**: Boolean flag for weekends
- **Quarter and seasonal features**: Categorical and numerical representations

#### Lag Features
- **Short-term lags**: 1-day, 7-day previous audience counts
- **Medium-term lags**: 14-day, 30-day previous audience counts
- These capture temporal dependencies and recent trends

#### Rolling Statistics
- **Rolling means**: 7-day, 14-day, 30-day windows
- **Rolling standard deviations**: To capture volatility
- **Rolling minimums and maximums**: To understand range patterns

#### Theater-Specific Features
- **Theater type encoding**: Encoded categorical theater types
- **Theater-level aggregations**: Average attendance per theater
- **Day-of-week specific patterns**: Theater-specific weekday/weekend patterns

### 4. Model Training

#### Models Evaluated
1. **Random Forest Regressor** - Baseline ensemble model
2. **Gradient Boosting Regressor** - Sequential boosting model
3. **XGBoost** - Optimized gradient boosting (Best performing model)
4. **LightGBM** - Fast gradient boosting framework

#### Model Performance

| Model | Validation RMSE | Validation MAE | R² Score |
|-------|----------------|----------------|----------|
| XGBoost | 16.36 | 11.01 | 0.716 |
| Gradient Boosting | 16.37 | 11.02 | 0.716 |
| LightGBM | 16.58 | 11.15 | 0.708 |
| Random Forest | 16.83 | 11.28 | 0.699 |

**Best Model: XGBoost** with ~72% R² score (explains 72% of variance in audience counts)

### 5. Hyperparameter Tuning
- Used `RandomizedSearchCV` for hyperparameter optimization
- Tuned key parameters: n_estimators, max_depth, learning_rate, subsample, etc.
- Applied pipeline-based approach with scaling and encoding

### 6. Weighted Ensemble Strategy

The final prediction uses a **weighted ensemble approach** combining multiple signals:

1. **Day-of-week patterns** (45% weight, confidence-based)
   - Historical patterns for specific day-of-week
   - Confidence weighting based on available historical data

2. **Recent trends** (45% combined weight)
   - 7-day recent average (30% weight)
   - 30-day recent average (15% weight)

3. **Theater baseline** (10% weight)
   - Overall theater average attendance

**Fallback mechanisms**: Ensures predictions for all cases, even with limited historical data

### 7. Prediction & Submission
- Prepared test data with same feature engineering pipeline
- Generated predictions using weighted ensemble strategy
- Saved predictions in required submission format

## Key Insights & Learnings

### Data Characteristics
- **Target variable**: High variability (Mean: 41.6, Median: 34.0, Std: 32.8)
- **Range**: 2 to 1,350 audience members (highly skewed distribution)
- **Temporal patterns**: Strong day-of-week effects and seasonal trends
- **Missing data**: Significant challenges requiring robust imputation strategies

### Model Insights
- **Feature engineering is critical**: Lag features and rolling statistics significantly improved performance
- **Time-series validation matters**: Standard train-test split would overestimate performance
- **Tree-based models excel**: XGBoost and LightGBM handle non-linear relationships and feature interactions well
- **Moderate overfitting observed**: Train RMSE (14.88) < Validation RMSE (16.36) for XGBoost

### Business Insights
- **Day-of-week effects** are theater-specific and significant
- **Weekend patterns** differ substantially from weekday patterns
- **Recent trends** (7-30 days) are strong predictors
- **Mean absolute error**: ~11 audience members (~26% error for average theater)

## Technical Stack

### Libraries Used
- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib, seaborn
- **Machine Learning**: 
  - scikit-learn (RandomForest, GradientBoosting, preprocessing, pipelines)
  - XGBoost
  - LightGBM
- **Model Evaluation**: RMSE, MAE, R² score
- **Optimization**: RandomizedSearchCV for hyperparameter tuning

## Results

- **Best Model Performance**: XGBoost with 16.36 RMSE and 0.716 R²
- **Prediction Accuracy**: Mean absolute error of ~11 audience members
- **Median Error**: ~8 audience members (most predictions are quite accurate)
- **95th Percentile Error**: ~32 audience members

## Recommendations for Future Improvements

1. **Data Enhancement**
   - Collect missing theater coordinates
   - Add external features: holidays, weather, local events
   - Include movie-specific features (genre, rating, release date)
   - Track promotional campaigns and special events

2. **Model Improvements**
   - Implement time-series cross-validation
   - Add regularization to reduce overfitting
   - Experiment with deep learning models (LSTM, Transformer)
   - Create specialized models for different theater types

3. **Feature Engineering**
   - Add holiday indicators
   - Include movie release dates and popularity metrics
   - Create interaction features (theater_type × day_of_week)
   - Add distance-based features (competitor theaters)
   - Include booking lead time features

4. **Evaluation & Monitoring**
   - Track performance by theater type/area
   - Analyze errors by day-of-week
   - Identify systematic biases
   - Monitor model drift over time

## Usage

1. **Prepare Environment**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm
   ```

2. **Run Notebook**
   - Open `MLP.ipynb` in Jupyter Notebook or Google Colab
   - Ensure all data files are in the `Input_Data/` directory
   - Update the `BASE_PATH` variable if needed (currently set for Kaggle environment)
   - Run all cells sequentially

3. **Generate Predictions**
   - The notebook will automatically:
     - Load and preprocess data
     - Engineer features
     - Train and evaluate models
     - Generate predictions using weighted ensemble
     - Save submission file

## Key Success Factors

1. **Domain-aware feature engineering**: Understanding cinema attendance patterns
2. **Proper time-series validation**: Respecting temporal order in train-test split
3. **Ensemble of complementary approaches**: Combining multiple models and strategies
4. **Robust handling of missing data**: Effective imputation and fallback mechanisms

## Project Status

✅ **Completed** - Full end-to-end solution implemented with:
- Comprehensive data preprocessing
- Extensive feature engineering
- Multiple model evaluation and comparison
- Hyperparameter optimization
- Weighted ensemble prediction strategy
- Final submission generation

---

**Note**: This project was developed as part of a time-series forecasting competition. The solution demonstrates best practices in feature engineering, model selection, and ensemble strategies for real-world forecasting problems.
