import pickle


loaded_model = pickle.load(open("finalized_model_linear.sav", 'rb'))

price = float(input("Enter the price: "))
result = int(loaded_model.predict([[price]])[0][0])
print(f"Predicted size for price {price}:", result)