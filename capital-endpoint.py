from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import HTMLResponse
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
import pandas as pd
import joblib

app = FastAPI()
templates = Jinja2Templates(directory='templates')
#model-source
model_path = 'model_test.joblib'
scaler_path = 'scaler.joblib'
encoder_path = 'encoder.joblib'
#load model
model = joblib.load(model_path)
scaler = joblib.load(scaler_path)
encoder = joblib.load(encoder_path)

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict_csv")
async def predict_csv(csvFile: UploadFile = File(...)):
    # Read CSV
    df = pd.read_csv(csvFile.file)
    if df.empty:
        return JSONResponse({"error": "Uploaded file is empty"}, status_code=400)

    # Preprocessing
    df['total_hutang'] = df['total_hutang'].astype(int)
    df['loan_to_value_ratio'] = df['total_hutang'] / df['Nilai_Agunan']
    df['Penghasilan_setelah_dipotong_pajak'] = df['Penghasilan_setelah_dipotong_pajak'].astype(int)
    df['Pengeluaran_dalam_Sebulan'] = df['Pengeluaran_dalam_Sebulan'].astype(str).str.replace('.', '').astype(int)
    df['Pendapatan_bulanan_tersedia'] = df['Penghasilan_setelah_dipotong_pajak'] - df['Pengeluaran_dalam_Sebulan']
    df['Pendapatan_bulanan_tersedia'] = df['Pendapatan_bulanan_tersedia'].clip(lower=0)

    # Drop unnecessary columns
    df = df.drop(columns=['aset'])

    # Split features
    catVar = ['modal', 'Networking(Jaringan)', 'surat_berharga', 'keluarga_besar', 
              'status_kepemilikan_aset', 'aset.1', 'Status_Lunas_Agunan']
    numVar = ['Penghasilan_setelah_dipotong_pajak', 'Nilai_Agunan', 'Jumlah_Agunan', 
              'harga_aset_lainnya', 'loan_to_value_ratio', 'Pendapatan_bulanan_tersedia']
    fixed = ['jumlah_aset', 'frekuensi_hutang', 'Modal_barang', 'Aset_Maya', 'tabungan', 
             'Mutasi_Rekening', 'Laporan_keuangan_aset', 'hutang_1', 'hutang_2', 'hutang_lainnya', 
             'total_hutang', 'aset_lainnya', 'total_asset', 'aset_mobil', 'aset_motor']

    df_cat = df[catVar]
    df_num = df[numVar]
    df_fixed = df[fixed]

    # Transform
    numerik_scaled = pd.DataFrame(scaler.transform(df_num), columns=df_num.columns)
    categorical_encoded = pd.DataFrame(encoder.transform(df_cat), columns=encoder.get_feature_names_out(df_cat.columns))

    df_cap = pd.concat([numerik_scaled, df_fixed, categorical_encoded], axis=1).dropna()

    # Predict
    predictions = model.predict(df_cap)
    df_pred = pd.DataFrame(predictions, columns=["Prediction"])

    # Return JSON (bisa langsung dikonsumsi JS di frontend)
    return JSONResponse({"predictions": df_pred.values.tolist(), "columns": df_pred.columns.tolist()})