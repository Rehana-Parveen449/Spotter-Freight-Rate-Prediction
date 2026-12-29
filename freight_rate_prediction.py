import pandas as pd 
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import HistGradientBoostingRegressor


# Data Loading 
data = pd.read_csv('data/train-test.csv')

# Data cleaning and preperation
print(data.columns)
print(data.info())
print(data.isna().sum())
print(data.shape)
print(data.duplicated().sum())
print(data.describe())
print((data['weight'] < 0).sum())
data.loc[data['weight'] <= 0, 'weight'] = np.nan
print((data['weight'] <= 0 ).sum())

for col in ['pickup', 'delivery', 'equipment']:
    print(col)
    print(data[col].value_counts(dropna = False))


data['pickup'] = data['pickup'].str.strip().str.title()
data['delivery'] = data['delivery'].str.strip().str.title()

print(data['pickup'].value_counts())
print(data['delivery'].value_counts())
data['date'] = pd.to_datetime(data['date'], errors = 'coerce')
print(data['date'].min())
print(data['date'].max())
print(data['date'].isna().sum())

#Data Splitting 
train = data[data['date'] < '2025-09-01'].copy()
test = data[data['date'] >= '2025-09-01'].copy()
print(train.shape, test.shape)

'''validation_data = pd.read_csv('data/validation.csv')
december_data = pd.read_csv('data/december-chart-inputs.csv')
print(validation_data.columns.tolist())
print(december_data.columns.tolist())'''
X_train = train[['pickup', 'delivery', 'distance', 'equipment', 'weight', 'date']]
y_train = train['posted_rate']

X_test = test[['pickup', 'delivery', 'distance', 'equipment', 'weight', 'date']]
y_test = test['posted_rate']
print(X_train.shape, y_train.shape, X_test.shape, y_test.shape)

median_weight = X_train['weight'].median()
print(median_weight)

X_train['weight'] = X_train['weight'].fillna(median_weight)
X_test['weight'] = X_test['weight'].fillna(median_weight)
print(X_train['weight'].isna().sum())
print(X_test['weight'].isna().sum())
print(X_train.isna().sum())
print(X_test.isna().sum())

# feature engineering the date
X_train['day_of_the_week'] = X_train['date'].dt.dayofweek
X_test['day_of_the_week'] = X_test['date'].dt.dayofweek
print(X_train[['date', 'day_of_the_week']].head())
print(X_train.dtypes)
X_train = X_train.drop(columns = ['date'])
X_test = X_test.drop(columns = ['date'])
print(X_train.shape, X_test.shape)

# One hot encoding 
categorical_columns = ['pickup', 'delivery', 'equipment', 'day_of_the_week']
X_train = pd.get_dummies(X_train, columns = categorical_columns, dtype = 'int8')
X_test = pd.get_dummies(X_test, columns = categorical_columns, dtype = 'int8')
print(X_train.shape, X_test.shape)     

X_test = X_test.reindex(columns = X_train.columns, fill_value = 0)
print(X_train.columns.equals(X_test.columns))

# Establishing a baseline 
baseline = y_train.median()
baseline_predictions = np.full(len(y_test), baseline)
print(mean_absolute_error(y_test, baseline_predictions))

# Linear Regression Model

model = LinearRegression()
model.fit(X_train, y_train)

predictions  = model.predict(X_test)
print(mean_absolute_error(y_test, predictions))

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rsquare = r2_score(y_test, predictions)
rmse = root_mean_squared_error(y_test, predictions)
print(f"MAE: {mae:.2f} |MSE: {mse:.2f} |RMSE: {rmse:.2f} |R2: {rsquare:.2f}")

# huge gap between linear model and the baseline found 

# Random Forest Regressor 
model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1) # due to less space in my laptop choosing lightweight random forest
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print(mean_absolute_error(y_test, predictions))

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rsquare = r2_score(y_test, predictions)
rmse = root_mean_squared_error(y_test, predictions)
print(f"MAE: {mae:.2f} |MSE: {mse:.2f} |RMSE: {rmse:.2f} |R2: {rsquare:.2f}")

# Gradient Boosting 
model = HistGradientBoostingRegressor(random_state = 42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print(mean_absolute_error(y_test, predictions))

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rsquare = r2_score(y_test, predictions)
rmse = root_mean_squared_error(y_test, predictions)
print(f"MAE: {mae:.2f} |MSE: {mse:.2f} |RMSE: {rmse:.2f} |R2: {rsquare:.2f}")

# All three models have huge gaps between MAE and RMSE .so more analysis on the way
# Checking the 10 worst predictions from gradient boosting 
errors = test[['distance', 'equipment', 'posted_rate']].copy()
errors['predicted_rate'] = predictions
errors['abs_error'] = abs(errors['posted_rate'] - errors['predicted_rate'])
print(errors.nlargest(10, 'abs_error').to_string(index = False))

errors['rate_per_mile'] = errors['posted_rate']/errors['distance']
print(errors['rate_per_mile'].describe())
print(errors.nlargest(10, 'abs_error')
      [['rate_per_mile', 'abs_error']])

errors['quote_signal'] = test['quote_signal']
print(errors.nlargest(10, 'abs_error')
      [['rate_per_mile', 'quote_signal', 'abs_error']])

X_train_quote = X_train.copy()
X_test_quote = X_test.copy()
X_train_quote['quote_signal'] = train['quote_signal']
X_test_quote['quote_signal'] = test['quote_signal']

# model trainig by keeping the quote_signal column
quote_model = HistGradientBoostingRegressor(random_state = 42)
quote_model.fit(X_train_quote, y_train)
predictions_quote = quote_model.predict(X_test_quote)
print(mean_absolute_error(y_test, predictions_quote))
print(root_mean_squared_error(y_test, predictions_quote))

#refitting the chosen best model using all the historic data 
X_full = data[['pickup', 'delivery', 'distance', 'equipment', 'weight', 'date']].copy()
y_full = data['posted_rate']

print(X_full.shape, y_full.shape)

#calculating a new median since the final model uses all the data including the old test portion

full_weight_median = X_full['weight'].median()
X_full['weight'] = X_full['weight'].fillna(full_weight_median)

print(X_full.shape, y_full.shape)
print(X_full['weight'].isna().sum())

#preparing the entire historical data for training 
X_full['day_of_the_week'] = X_full['date'].dt.dayofweek
X_full = X_full.drop(columns=['date'])

X_full = pd.get_dummies(
    X_full,
    columns=['pickup', 'delivery', 'equipment', 'day_of_the_week'],
    dtype='int8'
)

print(X_full.shape)

# training the final hist gradient boosting model
final_model = HistGradientBoostingRegressor(random_state=42)
final_model.fit(X_full, y_full)
print('Final model trained successfully')

# training the validation data 
validation_data = pd.read_csv('data/validation.csv')
december_data = pd.read_csv('data/december-chart-inputs.csv')
print(validation_data.columns.tolist())
print(december_data.columns.tolist())

print(validation_data.shape)
print(validation_data.isna().sum())
print(validation_data['load_id'].is_unique)

X_val = validation_data[['pickup', 'delivery', 'distance', 'equipment', 'weight', 'date']].copy()

for col in ['pickup', 'delivery']:
    X_val[col] = X_val[col].str.strip().str.title()

X_val.loc[X_val['weight'] <= 0, 'weight'] = np.nan
X_val['weight'] = X_val['weight'].fillna(full_weight_median)

print(X_val.isna().sum())


#One hot encoding the categorical columns -----again
X_val['date'] = pd.to_datetime(X_val['date'])
X_val['day_of_the_week'] = X_val['date'].dt.dayofweek
X_val = X_val.drop(columns=['date'])

X_val = pd.get_dummies(X_val, columns=['pickup', 'delivery', 'equipment', 'day_of_the_week'], dtype='int8')
X_val = X_val.reindex(columns=X_full.columns, fill_value=0)

print(X_val.shape)
print(X_val.columns.equals(X_full.columns))

#checking if every prediction is a valid and postitive number here 
val_predictions = final_model.predict(X_val)

print(len(val_predictions))
print(val_predictions[:5])
print(np.isfinite(val_predictions).all())
print((val_predictions > 0).all())

# matching the predictions with the load id in the template 
rate_map = pd.Series(val_predictions, index=validation_data['load_id'])

template = pd.read_csv('data/validation-predictions-template.csv')
template['predicted_rate'] = template['load_id'].map(rate_map)

print(template.head())
print(template.shape)
print(template['predicted_rate'].isna().sum())
print(template['load_id'].is_unique)

template[['load_id', 'predicted_rate']].to_csv('validation_predictions.csv', index=False)

print(december_data.shape)
print(december_data.head())
print(december_data.isna().sum())

X_dec = december_data.drop(columns=['predicted_rate']).copy()

for col in ['pickup', 'delivery']:
    X_dec[col] = X_dec[col].str.strip().str.title()

X_dec['date'] = pd.to_datetime(X_dec['date'])
X_dec['day_of_the_week'] = X_dec['date'].dt.dayofweek
X_dec = X_dec.drop(columns=['date'])

X_dec = pd.get_dummies(X_dec, columns=['pickup', 'delivery', 'equipment', 'day_of_the_week'], dtype='int8')
X_dec = X_dec.reindex(columns=X_full.columns, fill_value=0)

print(X_dec.shape)
print(X_dec.columns.equals(X_full.columns))

december_data['predicted_rate'] = final_model.predict(X_dec)

print(december_data[['date', 'predicted_rate']].head())
print(np.isfinite(december_data['predicted_rate']).all())
print((december_data['predicted_rate'] > 0).all())

december_data.to_csv('data/december-chart-inputs.csv', index=False)