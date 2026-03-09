import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM

def lstm_predict(series):

    scaler = MinMaxScaler()

    data = scaler.fit_transform(series.values.reshape(-1,1))

    X = []
    y = []

    lookback = 60

    for i in range(len(data)-lookback):
        X.append(data[i:i+lookback])
        y.append(data[i+lookback])

    X = np.array(X)
    y = np.array(y)

    model = Sequential()

    model.add(LSTM(50, return_sequences=True, input_shape=(lookback,1)))
    model.add(LSTM(50))
    model.add(Dense(1))

    model.compile(loss="mse", optimizer="adam")

    model.fit(X,y,epochs=10,batch_size=32,verbose=0)

    last = data[-lookback:]
    last = last.reshape((1,lookback,1))

    pred = model.predict(last)

    pred = scaler.inverse_transform(pred)

    return pred[0][0]