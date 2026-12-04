# Do Trees Improve Hotel Cancellation Predictions over Ridge Logistic Regression?

**Course:** ESE 4020/5420 – Statistics for Data Science, Fall 2026  
**Team Meber:** Shen Li, Yining Liang, Fenting Jin

## 1. Project Overview

Hotel cancellations create uncertainty in room occupancy and complicate hotel revenue and inventory planning. Predicting cancellation probabilities can help hotels identify higher-risk reservations and better anticipate changes in occupancy.

This project investigates whether tree-based models improve hotel booking cancellation prediction compared with Ridge Logistic Regression. We evaluate four models:

- Ridge Logistic Regression
- Decision Tree
- Random Forest
- Smoothed Decision Tree (robustness analysis)

Log loss is the primary evaluation metric, with ROC-AUC as a secondary metric.

## 2. Dataset

We use the public [Hotel Booking Demand Dataset](https://www.sciencedirect.com/science/article/pii/S2352340918315191), published by Antonio, de Almeida, and Nunes (2019).

The dataset consists of:
- **H1.csv:** 40,060 resort hotel bookings
- **H2.csv:** 79,330 city hotel bookings

We combine the two datasets and add a `hotel_type` indicator. The original 119,390 records are reduced to **119,209 bookings** after removing 180 records without recorded guests and one record with a negative average daily rate (ADR).

The target variable is `is_canceled`:
- `1`: Booking was cancelled.
- `0`: Booking was not cancelled.

The final modeling dataset contains 23 predictors, including booking lead time, stay length, guest composition, hotel type, distribution channel, market segment, previous booking history, and four engineered features:

- `log_lead_time`
- `total_nights`
- `total_guests`
- `is_family`

## 3. Data Preparation

The data preparation process includes:

- Combining and standardizing the city and resort hotel datasets.
- Auditing missing values, duplicate records, and unusual observations.
- Excluding records without any recorded guests and one record with negative ADR.
- Retaining apparent duplicate rows because the dataset does not provide reservation identifiers to confirm whether they represent duplicate bookings.
- Clipping ADR to the range [0, 1000].
- Excluding outcome-related and potentially post-booking variables to reduce feature-timing and leakage risks.

In particular, `deposit_type`, `required_car_parking_spaces`, and `total_of_special_requests` are excluded from all models.

Missing-value imputation, categorical encoding, scaling, and rare-category grouping are fitted within each training window to avoid information leakage.

## 4. Exploratory Data Analysis

The exploratory analysis focuses on the development cohort (July 2015–December 2016) and examines:

- Overall cancellation rates and differences between city and resort hotels.
- Cancellation patterns across booking lead-time groups.
- Relationships between length of stay and cancellation rates.
- Missing values, unusual observations, and feature distributions.

These analyses describe associations rather than causal relationships.

## 5. Modeling Methodology

We compare three primary classification models:

**Ridge Logistic Regression:** An L2-regularized logistic regression model used as the baseline. Its regularization parameter is selected from 13 candidate values.

**Decision Tree:** A single classification tree with `max_depth` and `min_samples_leaf` selected through validation.

**Random Forest:** An ensemble of 300 trees, with `min_samples_leaf` and `max_features` tuned using development validation log loss.

We also evaluate a **Smoothed Decision Tree** as a probability-estimation robustness analysis. Its leaf probabilities are shrunk toward the training cancellation rate, with the smoothing parameter selected using development validation data only.

All models use the same predictor specification and chronological validation windows.

## 6. Evaluation Strategy

We split the data chronologically by scheduled arrival date:

| Dataset | Arrival Period | Bookings |
|---|---|---:|
| Development | July 2015 – December 2016 | 78,590 |
| Held-out Test | January – August 2017 | 40,619 |

Model selection uses four expanding-window validation periods within the development cohort:

1. January–March 2016
2. April–June 2016
3. July–September 2016
4. October–December 2016

Hyperparameters are selected using mean validation log loss. The January–August 2017 cohort is held out from model development and used once for final evaluation.

**Evaluation Metrics:**
- Log Loss (primary metric)
- ROC-AUC (secondary metric)
- Precision, Recall, F1 Score, and Accuracy (threshold diagnostics at 0.5)

We use 2,000 weekly-block bootstrap resamples to estimate 95% confidence intervals for log loss and paired model differences. Model comparisons use shared bootstrap draws on the same evaluation observations.

## 7. Key Findings

On the held-out January–August 2017 test cohort:

| Model | Test Log Loss | ROC-AUC |
|---|---:|---:|
| Ridge Logistic Regression | 0.4826 | 0.8399 |
| Decision Tree | 0.4875 | 0.8296 |
| Random Forest | **0.4558** | **0.8583** |
| Smoothed Decision Tree | 0.4928 | 0.8273 |

The Random Forest achieves the lowest test log loss and highest ROC-AUC. Its paired log-loss difference from Ridge is -0.0268 (95% CI: [-0.0330, -0.0206]), indicating a clear improvement.

The single Decision Tree shows no clear improvement over Ridge, while the Smoothed Decision Tree performs worse on the held-out test cohort.

Overall, the results suggest that the improvement is specific to the Random Forest rather than to tree-based models in general.

## 8. Limitations

1. Feature Timing: Some retained variables (e.g., ADR and booking history) may not reflect information available at booking time, limiting real-time applicability.

2. Limited Generalizability: The test set covers only January–August 2017 and two hotels, so results may not extend to other periods or markets.

3. Model Scope: Only four models were compared; results cannot establish the general superiority of tree-based or linear methods.

4. Business Impact: Log loss and ROC-AUC measure predictive performance, not financial outcomes. Future work should incorporate operational costs such as overbooking and room allocation.

