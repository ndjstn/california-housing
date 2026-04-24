from sklearn.linear_model import LinearRegression


class BaselineOLS:
    def fit(self, X, y):
        self.model = LinearRegression()
        self.model.fit(X, y)
        return self.model

    def predict(self, X):
        return self.model.predict(X)
