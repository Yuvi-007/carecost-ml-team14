# Data and features

# Data and features

### 1. What this part does:
We analyze the healthcare insurance dataset to understand the data, identify missing values, study patterns and prepare useful features for machine learning. We also handle missing values, encode categorical columns and create new features like BMI categories, age groups and smoker-obesity combinations.

### 2. Main result:
We analyzed 4,000 training records and 1,500 testing records with 15 input features. We found 175 missing BMI values in training data and 66 in testing data. We also discovered that insurance claims are highly right-skewed, and only 479 out of 4,000 training records involved hospitalization (11.98%).

### 3. Why we chose this:
We chose these preprocessing and feature engineering techniques because raw data may contain missing values, categorical information and hidden patterns. BMI categories, age groups and smoker-obesity combinations can help machine learning models understand relationships that may not be obvious from individual columns.

### 4. One limit:
Median imputation is useful for handling missing BMI values, but it may not represent the actual BMI of every individual. Also, newly created features may not always improve model performance, so they need to be tested.

