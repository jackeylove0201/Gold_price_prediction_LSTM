import pandas as pd
import yfinance as yf
from time import sleep

# === 1. Đọc dữ liệu train gốc ===
train = pd.read_csv("data/train/train_full.csv")
train['date'] = pd.to_datetime(train['date'])

# === 2. Hàm tải dữ liệu từ Yahoo Finance và xử lý ===
def safe_download(ticker, name, start, end, delay=5):
    try:
        print(f"Tải dữ liệu {name} từ Yahoo Finance...")
        df = yf.download(ticker, start=start, end=end)
        if df.empty:
            print(f"⚠️ Không có dữ liệu {name}")
            return None
        df = df.reset_index()  # Đảm bảo cột Date không nằm trong index
        df['date'] = pd.to_datetime(df['Date'])  # Tạo cột 'date'
        return df
    except Exception as e:
        print(f"Lỗi khi tải {name}: {e}")
        return None

# === 3. Tải dữ liệu từ Yahoo Finance ===
start_date = train['date'].min().strftime('%Y-%m-%d')
end_date = train['date'].max().strftime('%Y-%m-%d')

# Tải VIX, GLD, EUR/USD
vix = safe_download("^VIX", "VIX", start_date, end_date)
sleep(10)  # Thêm thời gian chờ 5 giây để tránh quá tải
gld = safe_download("GLD", "GLD", start_date, end_date)
sleep(10)  # Thêm thời gian chờ 5 giây để tránh quá tải
eurusd = safe_download("EURUSD=X", "EUR/USD", start_date, end_date)

# === 4. Merge vào train nếu có dữ liệu ===
if vix is not None:
    vix = vix[['date', 'Close']].rename(columns={'Close': 'vix_index'})
    vix.reset_index(drop=True, inplace=True)  # Reset chỉ mục để đảm bảo merge chính xác
    train = train.merge(vix, on='date', how='left')

if gld is not None:
    gld = gld[['date', 'Volume']].rename(columns={'Volume': 'gld_volume'})
    gld.reset_index(drop=True, inplace=True)  # Reset chỉ mục để đảm bảo merge chính xác
    train = train.merge(gld, on='date', how='left')

if eurusd is not None:
    eurusd = eurusd[['date', 'Close']].rename(columns={'Close': 'eur_usd'})
    eurusd.reset_index(drop=True, inplace=True)  # Reset chỉ mục để đảm bảo merge chính xác
    train = train.merge(eurusd, on='date', how='left')

# === 5. Xuất kết quả ===
train.to_csv("train_full_enriched.csv", index=False)
print("✅ Đã lưu file train_full_enriched.csv kèm đặc trưng từ Yahoo Finance")
