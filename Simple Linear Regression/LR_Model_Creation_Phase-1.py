import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import pickle

dataset = pd.read_csv("real_estate_price_size.csv")
print("Dataset:", dataset)

independent_variable = dataset[["price"]]
print("Independent Variable (price):", independent_variable)
dependent_variable = dataset[["size"]]
print("Dependent Variable (size):", dependent_variable)

price_train, price_test, size_train, size_test = train_test_split(independent_variable, dependent_variable, test_size=0.25, random_state=0)

regressor = LinearRegression()
regressor.fit(price_train, size_train)

weight = regressor.coef_
print("Weight (coefficient):", weight)
bais = regressor.intercept_
print("Bias (intercept):", bais)

size_pred = regressor.predict(price_test)

r_square = r2_score(size_test, size_pred)
print("R-squared:", r_square)

filename = "finalized_model_linear.sav"

pickle.dump(regressor, open(filename, 'wb'))