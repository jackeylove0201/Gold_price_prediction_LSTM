import pandas as pd
from yahooquery import Ticker

ticker = Ticker("GC=F")

# Lấy dư dữ liệu từ 01/01/2025 đến 31/01/2025
df = ticker.history(start="2025-01-01", end="2025-01-31").reset_index()[["date", "close"]]
df.rename(columns={"date": "Date", "close": "Close"}, inplace=True)
df["Date"] = pd.to_datetime(df["Date"]).dt.date

# Giữ lại 10 ngày giao dịch đầu tiên (bỏ qua ngày nghỉ vì không có giá)
df_10days = df.head(10)

# Lưu ra CSV
output_file = "gold_10_trading_days_from_2025-01-01.csv"
df_10days.to_csv(output_file, index=False)

print("Đã lưu vào", output_file)
print(df_10days)
