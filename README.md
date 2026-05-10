# Customer Churn Prediction and Retention Dashboard

This project analyzes customer churn for a subscription-style business and creates a dashboard that helps identify high-risk customers, churn drivers, and retention opportunities.

The business question is:

> Which customers are likely to churn, why are they leaving, and what actions should the business take to retain them?

## Final Deliverables

1. **README file**
   - `README.md`

2. **Python analysis file**
   - `src/customer_churn_analysis.py`

3. **Dashboard PNG file**
   - `outputs/customer_churn_dashboard.png`

## Tools Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Power BI-style dashboard design

## Project Workflow

The Python file performs the full project workflow:

- Creates a realistic customer churn dataset
- Cleans and prepares the data
- Performs exploratory data analysis
- Creates churn-focused business KPIs
- Trains a churn prediction model
- Scores customers by churn probability
- Identifies the most important churn drivers
- Creates a dashboard PNG for portfolio presentation

## Key Business Questions

1. What is the overall churn rate?
2. Which contract types have the highest churn?
3. How does tenure affect churn?
4. Do customers with higher monthly charges churn more?
5. Which payment methods are linked to churn?
6. Which features are the strongest churn drivers?
7. Which customers should be prioritized for retention?
8. What retention actions should the business take?

## Dashboard Preview

![Customer Churn Dashboard](outputs/customer_churn_dashboard.png)

## Machine Learning Approach

The project uses a classification model to predict churn probability.

Modeling steps:

- Encode categorical variables
- Split data into train and test sets
- Train a Random Forest classifier
- Evaluate model performance
- Extract feature importance
- Score every customer with churn probability

## Dashboard Metrics

The dashboard includes:

- Total customers
- Churned customers
- Churn rate
- Average monthly charges
- Churn by contract type
- Churn by tenure group
- Churn by payment method
- Churn probability distribution
- Top churn drivers

## Business Insights

- Month-to-month customers are more likely to churn than long-term contract customers.
- Customers with short tenure usually show higher churn risk.
- Higher monthly charges can increase churn risk when customers do not see enough value.
- Electronic check or manual payment methods often show higher churn risk.
- A small group of high-risk customers can be targeted with focused retention offers.

## Recommendations

- Offer discounts or loyalty rewards to high-risk month-to-month customers.
- Create onboarding campaigns during the first 6 months of customer tenure.
- Encourage customers to move from monthly contracts to annual contracts.
- Review pricing for customers with high monthly charges and low tenure.
- Prioritize retention calls for customers with high churn probability.
- Track churn rate, retention rate, customer tenure, and high-risk customer count monthly.

## Resume Bullet

Built a customer churn prediction and retention dashboard using Python, Pandas, Scikit-learn, and Power BI-style visualization to identify churn drivers, score high-risk customers, and recommend retention strategies.

