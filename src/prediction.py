from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
import os
import pandas as pd
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.models import load_model
from tensorflow.keras.losses import MeanSquaredError
import pickle
# Import các hàm xử lý (giữ nguyên của bạn)
from model.model_prediction import preprocess_gold_price, predict_next_days, normalize_data, numerical_columns

app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app, resources={r"/*": {"origins": "*"}})

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {'csv'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,POST,OPTIONS')
    return response

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/upload', methods=['POST', 'OPTIONS'])
def upload_file():
    if request.method == 'OPTIONS':
        return jsonify({'status': 'ok'}), 200

    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file format'}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    print("Received file:", filepath, flush=True)

    # ====== ĐỌC & KIỂM TRA CỘT NGÀY ======
    df = pd.read_csv(filepath)

    # Nếu đã có cột 'date' thì parse, nếu không, thử đoán index datetime
    if 'date' in df.columns:
        try:
            df['date'] = pd.to_datetime(df['date'])
        except Exception as e:
            return jsonify({'error': f"Không thể parse cột 'date': {str(e)}"}), 400
    else:
        # Nếu không có cột date, thử dùng index nếu index là datetime
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index().rename(columns={'index': 'date'})
        else:
            return jsonify({'error': "Không tìm thấy cột 'date' trong file. Vui lòng cung cấp cột 'date' (YYYY-MM-DD)."}), 400

    # Sắp xếp theo ngày tăng dần và loại bỏ NA
    df = df.sort_values('date').dropna(subset=['date']).reset_index(drop=True)

    # ====== TIỀN XỬ LÝ RIÊNG (gọi hàm của bạn) ======
    # preprocess_gold_price có thể yêu cầu giữ cột date; mình giả sử nó trả DataFrame có 'date' và cột giá 'gold_price' hoặc tương tự.
    try:
        data_input_process = preprocess_gold_price(df.copy())
    except Exception as e:
        return jsonify({'error': f"preprocess_gold_price failed: {str(e)}"}), 500

    # Chuẩn hoá / normalize (giữ lại order cùng với cột date nếu hàm của bạn trả DataFrame)
    try:
        data_input_normalize, scaler_X, scaler_y = normalize_data(data_input_process, numerical_columns)
    except Exception as e:
        return jsonify({'error': f"normalize_data failed: {str(e)}"}), 500

    # ====== LẤY 30 BẢN GHI CUỐI ======
    if len(data_input_normalize) < 10:
        return jsonify({'error': 'Dữ liệu quá ngắn. Cần ít nhất 30 bản ghi để dự đoán.'}), 400

    last_30 = data_input_normalize[-10:].values  # shape (30, features)

    # ====== LOAD MODEL 1 LẦN & DỰ ĐOÁN ======
    try:
        model = load_model(
    "src/File_model/lstm_gold_price_model.h5",
    custom_objects={"mse": MeanSquaredError()},
    compile=False
)
    except Exception as e:
        return jsonify({'error': f"Không thể load model: {str(e)}"}), 500

    try:
       

        # Mở file pkl đã lưu
      
        days = 10
        predictions = predict_next_days(model, last_30, scaler_X, scaler_y, time_steps=10, days=days)
        # predictions: array shape (days, ) or (days,1)
        preds_list = [float(x) for x in predictions.flatten().tolist()]
    except Exception as e:
        return jsonify({'error': f"predict_next_days failed: {str(e)}"}), 500

    # ====== TẠO MẢNG NGÀY DỰ ĐOÁN ======
    # Lấy ngày lớn nhất từ data_input_process (nếu preprocess bảo tồn 'date')
    if 'date' in data_input_process.columns:
        last_date = pd.to_datetime(data_input_process['date'].max())
    else:
        # fallback: lấy từ df ban đầu
        last_date = df['date'].max()

    pred_start = last_date + pd.Timedelta(days=1)
    pred_dates = pd.date_range(start=pred_start, periods=len(preds_list), freq='D') \
              .strftime('%B %d, %Y') \
              .tolist()

    # ====== CHUYỂN ĐỔI & LÀM TRÒN ======
    # preds_list hiện là giá ETF (theo model của bạn). Nếu ETF ~ 1/10 vàng vật chất:
    preds_usd_ounce = [round(p * 10, 6) for p in preds_list]  # nếu muốn giữ ounce (tùy model)

    # Chuẩn hoá hiển thị (string) nếu muốn client không phải format nữa
    
    try:
        df_real = pd.read_csv(r"C:\Users\Admin\Desktop\Gold_price_prediction_LSTM\src\gold_10days_from_2025-01-01.csv")
        if not {'Date', 'Close'}.issubset(df_real.columns):
            return jsonify({'error': "File gold_10days_from_2025-01-01.csv phải có cột 'Date' và 'Close'"}), 500
        
        df_real['Date'] = pd.to_datetime(df_real['Date'])
        real_dates = df_real['Date'].dt.strftime('%B %d, %Y').tolist()
        real_prices = df_real['Close'].astype(float).tolist()
    except Exception as e:
        return jsonify({'error': f"Không thể đọc file gold_10days_from_2025-01-01.csv: {str(e)}"}), 500

    # ====== CHUYỂN ĐỔI & LÀM TRÒN ======
    preds_list = [float(x) for x in predictions.flatten().tolist()]
    preds_usd_ounce = [round(p * 10, 6) for p in preds_list]
    
    
   
   
    # ====== TRẢ VỀ JSON ======
    return jsonify({
    'pred_dates': real_dates,
    'real_prices': real_prices,
    'predictions': preds_usd_ounce,   # 👈 thêm dòng này
    'predictions_etf': preds_list,
    'predictions_usd_ounce': preds_usd_ounce,
}
), 200


if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)
