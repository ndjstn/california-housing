from sklearn.metrics import mean_squared_error, r2_score


def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    rmse = mean_squared_error(y_test, pred, squared=False)
    mae = mean_squared_error(y_test, pred, squared=False)
    r2 = r2_score(y_test, pred)
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "pred": pred}
