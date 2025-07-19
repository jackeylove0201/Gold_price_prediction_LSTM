import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def preprocess_gold_price(data):
    """
    Tiền xử lý cột gold_price: tạo rolling mean, cột lag và gắn nhãn cho thời kỳ tăng trưởng.
    
    :param data: DataFrame chứa dữ liệu ban đầu
    :return: DataFrame đã được xử lý
    """
    # 1. Tạo rolling mean cho gold_price (trị trung bình động trong 7 ngày)
    data['gold_price_rolling_mean'] = data['gold_price'].rolling(window=7).mean()

    # 2. Tạo cột lag cho giá vàng
    data['gold_price_lag1'] = data['gold_price'].shift(1)
    data['gold_price_lag2'] = data['gold_price'].shift(2)

    # 3. Tạo cột lag cho các biến khác như oil_price, usd_index, sp500, fed_rate, cpi_us, bond_yield
    data['oil_price_lag1'] = data['oil_price'].shift(1)
    data['usd_index_lag1'] = data['usd_index'].shift(1)
    data['sp500_lag1'] = data['sp500'].shift(1)
    data['fed_rate_lag1'] = data['fed_rate'].shift(1)
    data['cpi_us_lag1'] = data['cpi_us'].shift(1)
    data['bond_yield_lag1'] = data['bond_yield'].shift(1)

    # 4. Gắn nhãn thời kỳ tăng trưởng cho gold_price (dựa trên sự biến động lớn, như covid hay khủng hoảng năng lượng)
    # Giả sử nếu giá vàng tăng mạnh hơn 5% trong 30 ngày thì gọi là thời kỳ tăng trưởng
    data['growth_period'] = (data['gold_price'].pct_change(periods=30) > 0.05).astype(int)

    # Loại bỏ giá trị NaN (do tạo cột lag và rolling mean)
    data = data.dropna()
        # Tạo các tính năng từ 'date' (như tháng, ngày trong tuần, quý, v.v.)
    data['month'] = data['date'].dt.month
    data['day_of_week'] = data['date'].dt.dayofweek
    data['quarter'] = data['date'].dt.quarter

    # Loại bỏ cột 'date' vì không cần thiết cho LSTM
    data = data.drop(columns=['date'])

    return data

def normalize_data(train_data, val_data, test_data, numerical_columns):
    """
    Chuẩn hóa dữ liệu: MinMaxScaler cho các biến tính năng ngoại trừ gold_price và gold_price_lag1.
    
    :param train_data: Dữ liệu huấn luyện
    :param val_data: Dữ liệu validation
    :param test_data: Dữ liệu test
    :param numerical_columns: Danh sách các cột số liệu cần chuẩn hóa
    :return: Dữ liệu đã được chuẩn hóa
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    
    # Áp dụng MinMaxScaler cho cả cột 'gold_price' và 'gold_price_lag1' cùng với các biến khác
    cols_to_scale = [col for col in numerical_columns if col not in ['growth_period']]  # Exclude target
    
    # Chuẩn hóa dữ liệu dựa trên tập train
    train_data[cols_to_scale] = scaler.fit_transform(train_data[cols_to_scale])
    
    # Áp dụng transform cho tập validation và test
    val_data[cols_to_scale] = scaler.transform(val_data[cols_to_scale])
    test_data[cols_to_scale] = scaler.transform(test_data[cols_to_scale])
    
    return train_data, val_data, test_data, scaler

def create_dataset_for_lstm(data, time_steps=1):
    """
    Chuyển đổi dữ liệu thành định dạng [samples, timesteps, features] cho mô hình LSTM.
    
    :param data: Dữ liệu đã chuẩn hóa
    :param time_steps: Số lượng bước thời gian để tạo mẫu (timesteps)
    :return: Dữ liệu LSTM dạng numpy array
    """
    data_values = data.values
    
    X, y = [], []
    for i in range(len(data) - time_steps):
        X.append(data_values[i:i + time_steps, 1:])  # Chọn tất cả cột trừ cột 'date'
        y.append(data_values[i + time_steps, 0])  # Cột 'gold_price' là giá trị mục tiêu
    
    X = np.array(X)
    y = np.array(y)
    
    return X, y

# 1. Đọc dữ liệu từ ba file CSV
train_data = pd.read_csv('../data/train/train_data.csv')  # Đọc dữ liệu train
val_data = pd.read_csv('../data/val/val_data.csv')      # Đọc dữ liệu validation
test_data = pd.read_csv('../data/test/test_data.csv')    # Đọc dữ liệu test

# 2. Tiền xử lý cột gold_price
train_data['date'] = pd.to_datetime(train_data['date'], format='%Y-%m-%d')
val_data['date'] = pd.to_datetime(val_data['date'], format='%Y-%m-%d')
test_data['date'] = pd.to_datetime(test_data['date'], format='%Y-%m-%d')

train_data = preprocess_gold_price(train_data)
val_data = preprocess_gold_price(val_data)
test_data = preprocess_gold_price(test_data)

# 3. Định nghĩa các cột số liệu
numerical_columns = ['gold_price', 'oil_price', 'usd_index', 'sp500', 'fed_rate', 'cpi_us', 'bond_yield', 
                     'gold_price_lag1', 'gold_price_lag2', 'oil_price_lag1', 'usd_index_lag1', 'sp500_lag1', 
                     'fed_rate_lag1', 'cpi_us_lag1', 'bond_yield_lag1']

# 4. Chuẩn hóa dữ liệu với MinMaxScaler
train_data, val_data, test_data, scaler = normalize_data(train_data, val_data, test_data, numerical_columns)

# 5. Tạo dataset cho LSTM với time_steps = 30 (ví dụ 30 ngày)
time_steps = 30
X_train, y_train = create_dataset_for_lstm(train_data, time_steps)
X_val, y_val = create_dataset_for_lstm(val_data, time_steps)
X_test, y_test = create_dataset_for_lstm(test_data, time_steps)

# 6. Kiểm tra dữ liệu đã chuẩn hóa và có sẵn cho LSTM
print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
print(f"X_val shape: {X_val.shape}, y_val shape: {y_val.shape}")
print(f"X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")
# Xuất các tập dữ liệu đã chuẩn hóa ra file CSV
train_data.to_csv('../data/processed/train_data_normalized.csv', index=False)
val_data.to_csv('../data/processed/val_data_normalized.csv', index=False)
test_data.to_csv('../data/processed/test_data_normalized.csv', index=False)

print("Dữ liệu đã được xuất ra thành công!")
