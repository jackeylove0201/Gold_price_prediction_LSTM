import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping
import joblib  # Dùng joblib để lưu scaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# Hàm tính RSI
def compute_rsi(data, window=14):
    delta = data['gold_price'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

# Hàm tính MACD
def compute_macd(data, short_window=12, long_window=26, signal_window=9):
    ema_short = data['gold_price'].ewm(span=short_window, adjust=False).mean()
    ema_long = data['gold_price'].ewm(span=long_window, adjust=False).mean()
    
    macd = ema_short - ema_long
    signal = macd.ewm(span=signal_window, adjust=False).mean()
    histogram = macd - signal
    
    return macd, signal, histogram

# Tiền xử lý dữ liệu (tạo các đặc trưng mới)
# Tiền xử lý dữ liệu (tạo các đặc trưng mới)
def preprocess_gold_price(data):
    """
    Tiền xử lý cột gold_price: tạo rolling mean, cột lag và gắn nhãn cho thời kỳ tăng trưởng.
    
    :param data: DataFrame chứa dữ liệu ban đầu
    :return: DataFrame đã được xử lý
    """
    # Tạo rolling mean cho gold_price (trị trung bình động trong 30 và 50 ngày)
    data['gold_price_rolling_mean_30'] = data['gold_price'].rolling(window=30).mean()
    data['gold_price_rolling_mean_50'] = data['gold_price'].rolling(window=50).mean()
    
    
    # Tạo cột lag cho giá vàng
    data['gold_price_lag1'] = data['gold_price'].shift(1)
    

    # Tạo cột lag cho các biến khác như oil_price, usd_index, sp500, fed_rate, cpi_us, bond_yield
    data['oil_price_lag3'] = data['oil_price'].shift(3)
    data['usd_index_lag3'] = data['usd_index'].shift(3)
    data['sp500_lag3'] = data['sp500'].shift(3)
    data['fed_rate_lag3'] = data['fed_rate'].shift(3)
    data['cpi_us_lag3'] = data['cpi_us'].shift(3)
    data['bond_yield_lag3'] = data['bond_yield'].shift(3)
    
    data['gold_oil_ratio'] = data['gold_price'] / data['oil_price']
    data['gold_usd_ratio'] = data['gold_price'] / data['usd_index']
    data['gold_fed_ratio'] = data['gold_price'] / data['fed_rate']
    data['gold_cpi_ratio'] = data['gold_price'] / data['cpi_us']
    
    
    


    # Tạo chỉ số chênh lệch lợi suất trái phiếu (bond yield spread)
    data['bond_yield_spread'] = data['bond_yield'] - data['bond_yield'].shift(1)
    # Loại bỏ giá trị NaN (do tạo cột lag và rolling mean)
    data = data.dropna()
    
    # Tạo các tính năng từ 'date' (như tháng, ngày trong tuần, quý, v.v.)
    data['month'] = data['date'].dt.month
    data['day_of_week'] = data['date'].dt.dayofweek
    data['quarter'] = data['date'].dt.quarter
    
    # Tính RSI cho giá vàng và thêm vào dataframe
    data['RSI'] = compute_rsi(data)

    # Tính MACD, Signal line và Histogram và thêm vào dataframe
    data['MACD'], data['Signal_Line'], data['Histogram'] = compute_macd(data)
    data['gold_price_ema_30'] = data['gold_price'].ewm(span=30, adjust=False).mean()
    data['gold_price_rolling_mean_7'] = data['gold_price'].rolling(window=7).mean()
    
     # Tạo sự thay đổi theo quý
    data['quarterly_change'] = data['gold_price'].pct_change(periods=90)

    # Loại bỏ cột 'date' vì không cần thiết cho LSTM
    data = data.drop(columns=['date'])
    data = data.dropna()  # Loại bỏ các hàng có giá trị NaN sau khi tính toán RSI và MACD
    return data

# Chuẩn hóa dữ liệu: MinMaxScaler cho tất cả các biến
def normalize_data(data, numerical_columns):
    """
    Chuẩn hóa dữ liệu và scaler riêng cho cột target (gold_price)
    """
    target_col = 'gold_price'
    
    # Tạo scaler cho đặc trưng (features) và mục tiêu (target)
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    # Chuẩn hóa các đặc trưng (X) - tất cả các cột trừ cột 'gold_price'
    data[numerical_columns] = scaler_X.fit_transform(data[numerical_columns])

    # Chuẩn hóa cột mục tiêu (gold_price) - riêng biệt
    data[[target_col]] = scaler_y.fit_transform(data[[target_col]])

    # Lưu scaler đã huấn luyện vào file
    joblib.dump(scaler_X, 'scaler_X.pkl')  # Lưu scaler cho đặc trưng (X)
    joblib.dump(scaler_y, 'scaler_y.pkl')  # Lưu scaler cho mục tiêu (y)

    return data, scaler_X, scaler_y

def create_dataset_for_lstm(data, time_steps=30):
    """
    Chuyển đổi dữ liệu thành định dạng [samples, timesteps, features] cho mô hình LSTM.
    
    :param data: Dữ liệu đã chuẩn hóa (DataFrame hoặc numpy array)
    :param time_steps: Số lượng bước thời gian để tạo mẫu (timesteps)
    :return: Dữ liệu LSTM dạng numpy array (X, y)
    """
    data_values = data.values
    
    X, y = [], []
    for i in range(len(data) - time_steps):
        X.append(data_values[i:i + time_steps, 1:])  # Chọn tất cả cột trừ cột 'gold_price'
        y.append(data_values[i + time_steps, 0])  # Cột 'gold_price' là giá trị mục tiêu
    
    # Chuyển đổi list thành numpy array
    X = np.array(X)
    y = np.array(y)
    
    # Đảm bảo dữ liệu đầu vào có đúng shape: (samples, timesteps, features)
    X = X.reshape(X.shape[0], time_steps, X.shape[2])  # Số đặc trưng là X.shape[2]
    
    # Reshape y cho phù hợp với output của LSTM (một giá trị cho mỗi mẫu)
    y = y.reshape(-1, 1)  # Cột mục tiêu 'gold_price'
    
    return X, y

# # Đọc dữ liệu từ file train_full và test_data
# train_data = pd.read_csv('data/train/train_full.csv')  # Đọc dữ liệu train
# test_data = pd.read_csv('data/test/test_data.csv')    # Đọc dữ liệu test

# # Tiền xử lý dữ liệu
# train_data['date'] = pd.to_datetime(train_data['date'], format='%Y-%m-%d')
# test_data['date'] = pd.to_datetime(test_data['date'], format='%Y-%m-%d')

# train_data = preprocess_gold_price(train_data)
# test_data = preprocess_gold_price(test_data)


# Định nghĩa các cột số liệu
numerical_columns = [ 'oil_price', 'usd_index', 'sp500', 'fed_rate', 'cpi_us', 'bond_yield', 
                     'gold_price_lag1', 'oil_price_lag3', 'usd_index_lag3', 'sp500_lag3',
                     'fed_rate_lag3', 'cpi_us_lag3', 'bond_yield_lag3','gold_oil_ratio','gold_cpi_ratio'
                     ,'gold_usd_ratio','gold_fed_ratio','gold_price_rolling_mean_7','quarterly_change'
                     ,"RSI", "MACD", "Signal_Line", "Histogram",'gold_price_ema_30',
                       'gold_price_rolling_mean_30', 
                     'gold_price_rolling_mean_50']

# # Chuẩn hóa dữ liệu và lưu scaler
# train_data, scaler_X, scaler_y = normalize_data(train_data, numerical_columns)
# test_data, scaler_X_test, scaler_y_test = normalize_data(test_data, numerical_columns) # Chỉ sử dụng scaler đã huấn luyện từ train_data
# Lưu scaler cho sau này (tải lại scaler khi làm việc với dữ liệu test)
# joblib.dump(scaler_X, 'scaler_X.pkl')
# joblib.dump(scaler_y, 'scaler_y.pkl')
# joblib.dump(scaler_X_test, 'scaler_X_test.pkl')  # Lưu scaler cho đặc trưng (X) của dữ liệu test
# joblib.dump(scaler_y_test, 'scaler_y_test.pkl')  # Lưu scaler cho mục tiêu (y) của dữ liệu test
# Tạo dataset cho LSTM
# time_steps = 30
# X_train, y_train = create_dataset_for_lstm(train_data, time_steps)

# X_test, y_test = create_dataset_for_lstm(test_data, time_steps)


# def build_lstm_model(input_shape):

#     model = Sequential()
    
#     # LSTM layer 1 with Dropout and BatchNormalization
#     model.add(LSTM(128, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])))
#     model.add(Dropout(0.3))  # Dropout layer to prevent overfitting
#     model.add(BatchNormalization())  # BatchNormalization to stabilize training

#     # LSTM layer 2 with Dropout
#     model.add(LSTM(128, return_sequences=True))
#     model.add(Dropout(0.3))

#     # LSTM layer 3 with Dropout
#     model.add(LSTM(64))
#     model.add(Dropout(0.3))

#     # Dense output layer
#     model.add(Dense(1))

#     model.compile(optimizer='adam', loss='mean_squared_error')
    
#     return model


# from tensorflow.keras.callbacks import EarlyStopping
# # Implementing EarlyStopping to avoid overfitting
# early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
# model = build_lstm_model((X_train.shape[1], X_train.shape[2]))
# model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.2, callbacks=[early_stopping])

# model.save('File_model/lstm_gold_price_model.h5')
# Dự đoán giá vàng từ dữ liệu kiểm tra
# predictions = model.predict(X_test)

# Đánh giá mô hình
# mse = mean_squared_error(y_test, predictions)
# mae = mean_absolute_error(y_test, predictions)
# r2 = r2_score(y_test, predictions)

# print(f'Mean Squared Error: {mse}')
# print(f'Mean Absolute Error: {mae}')
# print(f'R2 Score: {r2}')



def predict_next_days(model, last_data, scaler_X, scaler_y, time_steps=30, days=10):
    """
    Dự đoán giá vàng trong `days` ngày tiếp theo bằng mô hình LSTM.
    """
    # Tách đặc trưng (không bao gồm cột gold_price — giả sử là cột đầu tiên)
    features_data = last_data[:, 1:]  # shape: (30, num_features)

    input_data = features_data[-time_steps:].reshape(1, time_steps, features_data.shape[1])
    predictions = []

    for _ in range(days):
        # 1. Dự đoán giá vàng (scale)
        pred_scaled = model.predict(input_data, verbose=0)[0, 0]  # lấy 1 giá trị dự đoán

        # 2. Tạo dòng dữ liệu đặc trưng mới: chèn giá vàng dự đoán vào vị trí phù hợp
        # Giả lập một dòng feature mới với num_features
        last_features = input_data[0, -1, :].copy()  # Lấy dòng đặc trưng mới nhất
        # Chèn giá trị dự đoán (scale) vào vị trí tương ứng của gold_price (cột đầu tiên giả định)
        new_row = last_features.copy()
        # Nếu gold_price là đặc trưng đầu tiên → bạn có thể gán tại index phù hợp (ví dụ 0)
        new_row[0] = pred_scaled  # ⚠️ Chỗ này bạn phải biết vị trí gold_price trong features
        
        # 3. Cập nhật input_data
        input_data = np.concatenate([input_data[0, 1:], new_row.reshape(1, -1)], axis=0)
        input_data = input_data.reshape(1, time_steps, features_data.shape[1])
    
        predictions.append(pred_scaled)
     
    # 4. Chuyển đổi về giá trị gốc
    predictions_actual = scaler_y.inverse_transform(np.array(predictions).reshape(-1, 1))

    return predictions_actual.flatten()
# # Giả sử bạn đã có dữ liệu cuối cùng (last_data) và mô hình LSTM đã huấn luyện
# last_data = test_data[-30:].values  # Chọn 30 ngày cuối cùng trong test_data (30, 31)
# print(test_data[-30:].head())

# # Dự đoán 10 ngày tiếp theo
# predictions = predict_next_days(model, last_data, scaler_X, scaler_y, time_steps=30, days=10)

# print(predictions)  # In ra kết quả dự đoán cho 10 ngày
