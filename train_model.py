import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
import os
import sqlite3

# Dosya yolları
DB_PATH = "space_weather.db"
CSV_PATH = "sample_space_weather_data.csv"
MODEL_PATH = "storm_model.pkl"

def generate_sample_data(num_samples=2000):
    """
    Eğer veritabanında yeterli geçmiş yoksa (modelin MA hesaplaması için),
    sanal (mock) olarak 2000 saatlik bir rastgele CSV oluşturur.
    """
    print("Sanal tarihsel uzay havası verisi oluşturuluyor...")
    dates = pd.date_range(end=pd.Timestamp.now(), periods=num_samples, freq='h')
    
    # Sentetik uzay havası verileri yaratıyoruz
    solar_wind_speed = np.random.normal(loc=400, scale=100, size=num_samples)
    bz_magnetfield = np.random.normal(loc=0, scale=5, size=num_samples)
    proton_density = np.random.normal(loc=5, scale=2, size=num_samples)
    
    solar_wind_speed = np.clip(solar_wind_speed, 250, 1000)
    proton_density = np.clip(proton_density, 0.1, 50)
    
    # Basit bir simülasyon mantığı ile gerçekçi bir Kp-indeksi hesaplayalım
    kp_index = 2.0 + (solar_wind_speed > 500) * 1.5 + (bz_magnetfield < -3.0) * 2.0
    kp_index += np.random.normal(0, 0.5, size=num_samples)
    kp_index = np.clip(kp_index, 0, 9)
    
    df = pd.DataFrame({
        'timestamp': dates,
        'solar_wind_speed': solar_wind_speed,
        'bz_magnetfield': bz_magnetfield,
        'proton_density': proton_density,
        'kp_index': kp_index
    })
    
    df.to_csv(CSV_PATH, index=False)
    print(f"Sanal eğitim verisi {CSV_PATH} konumuna kaydedildi.\n")
    return CSV_PATH

def load_data():
    """ Veriyi SQLite'dan yükler, eğer veri yetersizse örnek CSV'ye düşer. """
    df = pd.DataFrame()
    
    if os.path.exists(DB_PATH):
        try:
            conn = sqlite3.connect(DB_PATH)
            df = pd.read_sql_query("SELECT * FROM space_weather_data ORDER BY timestamp ASC", conn)
            conn.close()
            # Timestamp'i datetime'a çevir
            if not df.empty:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
        except Exception as e:
            print(f"SQLite okuma hatası: {e}")
            
    # SQLite henüz bomboşsa veya 24 saatten azsa (Feature engineering için hareketli ortalama gerektiğinden)
    if len(df) < 24:
        print("SQLite veritabanında henüz yeteri kadar geçmiş veri birikmemiş.")
        if not os.path.exists(CSV_PATH):
            generate_sample_data()
        df = pd.read_csv(CSV_PATH)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
    else:
        print(f"Veritabanından {len(df)} kayıt yüklendi.")
        
    return df

def feature_engineering(df):
    """
    Girdiler (Features): Son 6 saatin (6 satır) hareketli ortalamaları.
    Hedef (Target): 3 saat sonraki Kp-endeksi.
    """
    print("Feature Engineering işlemi uygulanıyor...")
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    window = 6 # Son 6 saat (eğer veri saatlik ise)
    
    # Eğer proton_density SQLite'ta yoksa veya None olarak kaydediliyorsa mock bir dizi ekleyelim
    if 'proton_density' not in df.columns:
        df['proton_density'] = np.random.normal(loc=5, scale=2, size=len(df))
    
    df['solar_wind_speed_ma'] = df['solar_wind_speed'].rolling(window=window).mean()
    df['bz_magnetfield_ma'] = df['bz_magnetfield'].rolling(window=window).mean()
    df['proton_density_ma'] = df['proton_density'].rolling(window=window).mean()
    df['kp_index_ma'] = df['kp_index'].rolling(window=window).mean()
    
    # 3 saat sonraki Kp-indeksi (Satırları -3 kaydırıyoruz)
    df['target_kp_3h'] = df['kp_index'].shift(-3)
    
    # Rolling (hareketli ortalama) ve shift (kaydırma) sonucu ortaya çıkan NaN boşlukları atıyoruz
    df = df.dropna()
    
    return df

def main():
    # 1. Veri Yükleme
    df = load_data()
    
    # 2. Feature Engineering
    df = feature_engineering(df)
    
    # Modele girecek Feature'lar (X) ve Hedef Değişken (y)
    features = ['solar_wind_speed_ma', 'bz_magnetfield_ma', 'proton_density_ma', 'kp_index_ma']
    X = df[features]
    y = df['target_kp_3h']
    
    # 3. Eğitim / Test Ayrımı
    print("Veri Kümesi Ayrılıyor (80% Train, 20% Test)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("RandomForestRegressor eğitiliyor...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # 4. Değerlendirme
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    
    print("\n--- Model Performansı ---")
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    
    # 5. Modeli Kaydetme
    joblib.dump(model, MODEL_PATH)
    print(f"\nEğitim tamamlandı! Model '{MODEL_PATH}' adıyla kaydedildi.")

if __name__ == "__main__":
    main()
