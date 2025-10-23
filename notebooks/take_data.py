# import pandas as pd
# from yahooquery import Ticker

# ticker = Ticker("GC=F")

# # Lấy dư dữ liệu từ 01/01/2025 đến 31/01/2025
# df = ticker.history(start="2025-01-01", end="2025-01-31").reset_index()[["date", "close"]]
# df.rename(columns={"date": "Date", "close": "Close"}, inplace=True)
# df["Date"] = pd.to_datetime(df["Date"]).dt.date

# # Giữ lại 10 ngày giao dịch đầu tiên (bỏ qua ngày nghỉ vì không có giá)
# df_10days = df.head(10)

# # Lưu ra CSV
# output_file = "gold_10_trading_days_from_2025-01-01.csv"
# df_10days.to_csv(output_file, index=False)

# print("Đã lưu vào", output_file)
# print(df_10days)
# import pandas as pd
# from yahooquery import Ticker

# # Lấy dữ liệu giá vàng
# ticker = Ticker("GC=F")

# # Lấy dữ liệu từ 05/01/2015 đến 29/06/2023
# df = ticker.history(start="2023-06-30", end="2024-12-31").reset_index()

# # Giữ lại ngày và volume để tính change
# df = df[["date", "close", "volume"]]

# # Tính phần trăm thay đổi theo ngày (Change)
# df["Change"] = df["close"].pct_change() * 100

# # Giữ lại các cột cần thiết
# df = df[["date", "volume", "Change"]]

# # Đổi tên cột cho rõ ràng
# df.rename(columns={"date": "Date", "volume": "Volume"}, inplace=True)

# # Bỏ hàng đầu tiên (vì không có % thay đổi)
# df = df.dropna()

# # Lưu file CSV
# output_file = "gold_volume_change_2015_2023.csv"
# df.to_csv(output_file, index=False)

# print(f"✅ Đã lưu dữ liệu vào: {output_file}")
# print(df.head(10))



# import pandas as pd

# train_df = pd.read_csv(r"C:\Users\Admin\Desktop\Gold_price_prediction_LSTM\data\test\test_data.csv")
# train_df.columns = train_df.columns.str.strip().str.lower()  # chuẩn hóa cột về chữ thường, bỏ khoảng trắng
# print(train_df.columns)  # xem lại tên cột thật

# gold_df = pd.read_csv("gold_volume_change_2015_2023.csv")
# gold_df.columns = gold_df.columns.str.strip().str.lower()

# # Giả sử cột ngày là 'date'
# train_df['date'] = pd.to_datetime(train_df['date'])
# gold_df['date'] = pd.to_datetime(gold_df['date'])

# train_df = pd.merge(train_df, gold_df[['date', 'volume', 'change']], on='date', how='left')
# train_df.fillna(method='ffill', inplace=True)

# train_df.to_csv("test_data.csv", index=False)
# print("✅ Đã thêm cột Volume và Change vào train_full.csv")


import pandas as pd

# Danh sách các file cần xử lý
files = [r'C:\Users\Admin\Desktop\Gold_price_prediction_LSTM\data\train\train_full.csv', r'C:\Users\Admin\Desktop\Gold_price_prediction_LSTM\data\test\test_data.csv']

# Các cột cần xóa
cols_to_drop = ['volume', 'change']

for file in files:
    try:
        df = pd.read_csv(file)
        print(f"📄 Đang xử lý file: {file}")

        # Chỉ xóa các cột có tồn tại (tránh lỗi nếu thiếu cột)
        df = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors='ignore')

        # Ghi đè lại file gốc
        df.to_csv(file, index=False)
        print(f"✅ Đã xóa cột {cols_to_drop} trong {file}\n")

    except Exception as e:
        print(f"❌ Lỗi khi xử lý {file}: {e}\n")

