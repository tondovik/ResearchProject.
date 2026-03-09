def combine(arima_pred, lstm_pred, sentiment):

    base = (arima_pred + lstm_pred) / 2

    adjusted = base * (1 + sentiment*0.02)

    return adjusted