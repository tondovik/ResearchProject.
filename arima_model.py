from statsmodels.tsa.arima.model import ARIMA

def arima_predict(series):

    model = ARIMA(series, order=(5,1,0))
    model_fit = model.fit()

    forecast = model_fit.forecast(steps=1)

    return forecast[0]