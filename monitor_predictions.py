"""
Katman 3: RMSE Monitoring — Tahmin Doğruluğu Takibi
====================================================
"Modelimiz ne kadar yanılıyor?" sorusunu yanıtlar.

Her 10 dakikada bir çalışan background job ile tahminleri ve
gerçekleşen değerleri karşılaştırıp RMSE hesaplar.

Kullanım (manuel):
    python monitor_predictions.py --report
    python monitor_predictions.py --log-prediction 2.5 3.1
"""
import sqlite3
import math
import logging
import argparse
from datetime import datetime, timedelta, timezone

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

MONITOR_DB = "prediction_monitor.db"


def init_monitor_db():
    """Tahmin takip tablosunu oluşturur (yoksa)."""
    conn = sqlite3.connect(MONITOR_DB)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS prediction_log (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            logged_at   TEXT NOT NULL,
            predicted_kp REAL NOT NULL,
            actual_kp   REAL,       -- 3 saat sonra doldurulur
            is_resolved INTEGER DEFAULT 0
        )
    """)
    conn.commit()
    conn.close()
    logger.info("Monitor DB hazır.")


def log_prediction(predicted_kp: float):
    """
    Yeni bir tahmin kaydeder. Gerçek değer 3 saat sonra doldurulacak.
    main.py'deki /api/predict-storm endpoint'inden çağrılabilir.
    """
    conn = sqlite3.connect(MONITOR_DB)
    conn.execute(
        "INSERT INTO prediction_log (logged_at, predicted_kp) VALUES (?, ?)",
        (datetime.now(timezone.utc).isoformat(), round(predicted_kp, 2))
    )
    conn.commit()
    conn.close()
    logger.info(f"Tahmin kaydedildi: predicted_kp={predicted_kp:.2f}")


def resolve_predictions(actual_kp: float):
    """
    Son 3+ saat önce yapılmış bekleyen tahminlere gerçek değeri atar.
    Ana veri çekme döngüsünde (background_data_fetcher) her çalıştığında
    çağrılabilir.
    """
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
    conn = sqlite3.connect(MONITOR_DB)
    cursor = conn.execute(
        """
        UPDATE prediction_log
        SET actual_kp = ?, is_resolved = 1
        WHERE logged_at <= ? AND is_resolved = 0
        """,
        (round(actual_kp, 2), cutoff)
    )
    updated = cursor.rowcount
    conn.commit()
    conn.close()
    if updated > 0:
        logger.info(f"{updated} tahmin gerçek değerle eşleştirildi: actual_kp={actual_kp:.2f}")


def calculate_rmse() -> dict:
    """
    Çözülmüş tahminler için RMSE ve MAE hesaplar.
    Daha az hata = daha iyi model.
    """
    conn = sqlite3.connect(MONITOR_DB)
    rows = conn.execute(
        "SELECT predicted_kp, actual_kp FROM prediction_log WHERE is_resolved = 1"
    ).fetchall()
    conn.close()

    if not rows:
        return {"status": "Henüz çözülmüş tahmin yok.", "count": 0}

    errors = [actual - predicted for predicted, actual in rows]
    mae   = sum(abs(e) for e in errors) / len(errors)
    rmse  = math.sqrt(sum(e**2 for e in errors) / len(errors))
    bias  = sum(errors) / len(errors)  # Pozitif = daima düşük tahmin

    result = {
        "toplam_tahmin": len(rows),
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "Bias": round(bias, 4),
        "yorumlama": _interpret_rmse(rmse),
    }
    return result


def _interpret_rmse(rmse: float) -> str:
    """RMSE degerini anlasılır Turkce metne cevirir."""
    if rmse < 0.5:
        return "[MUKEMMEL] Model oldukca isabetli."
    elif rmse < 1.0:
        return "[IYI] Kucuk hatalar var, uretilebilir."
    elif rmse < 2.0:
        return "[KABUL EDILEBILIR] Daha fazla egitim verisi oneririz."
    else:
        return "[ZAYIF] Model yeniden egitilmeli veya ozellikler gozden gecirilmeli."


def print_report():
    """Konsola okunabilir rapor yazdırır."""
    conn = sqlite3.connect(MONITOR_DB)
    total    = conn.execute("SELECT COUNT(*) FROM prediction_log").fetchone()[0]
    pending  = conn.execute("SELECT COUNT(*) FROM prediction_log WHERE is_resolved=0").fetchone()[0]
    resolved = conn.execute("SELECT COUNT(*) FROM prediction_log WHERE is_resolved=1").fetchone()[0]

    # Son 10 karşılaştırmayı göster
    recent = conn.execute(
        """
        SELECT logged_at, predicted_kp, actual_kp
        FROM prediction_log
        WHERE is_resolved = 1
        ORDER BY id DESC LIMIT 10
        """
    ).fetchall()
    conn.close()

    print("="*55)
    print("   SOLAR SENTINEL - TAHMIN IZLEME RAPORU")
    print("="*55)
    print(f"  Toplam Kayıt  : {total}")
    print(f"  Çözülmüş      : {resolved}")
    print(f"  Bekleyen (3h) : {pending}")
    print("-"*55)

    metrics = calculate_rmse()
    if metrics.get("toplam_tahmin", 0) > 0:
        print(f"  RMSE  : {metrics['RMSE']}")
        print(f"  MAE   : {metrics['MAE']}")
        print(f"  Bias  : {metrics['Bias']} {'(dusuk tahmin egilimi)' if metrics['Bias'] > 0 else '(yuksek tahmin egilimi)' if metrics['Bias'] < 0 else ''}")
        print(f"  -> {metrics['yorumlama']}")
    else:
        print("  (Henüz karşılaştırılabilir veri yok)")

    if recent:
        print("\n" + "-"*55)
        print("  Son 10 Tahmin vs Gerçek:")
        print(f"  {'Zaman':<22} {'Tahmin':>8} {'Gercek':>8} {'Fark':>8}")
        print(f"  {'-'*22} {'-'*8} {'-'*8} {'-'*8}")
        for row in recent:
            logged_at, predicted, actual = row
            diff = actual - predicted
            icon = "[OK]" if abs(diff) < 1.0 else ("[?]" if abs(diff) < 2.0 else "[!!]")
            print(f"  {logged_at[:19]:<22} {predicted:>8.2f} {actual:>8.2f} {diff:>+8.2f} {icon}")
    print("="*55 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Solar Sentinel Tahmin Monitörü")
    parser.add_argument("--report", action="store_true", help="RMSE raporunu göster")
    parser.add_argument("--log-prediction", type=float, nargs=2,
                        metavar=("PREDICTED", "ACTUAL"),
                        help="Manuel tahmin ekle: --log-prediction 3.5 4.1")
    parser.add_argument("--init", action="store_true", help="Veritabanını oluştur")
    args = parser.parse_args()

    init_monitor_db()

    if args.init:
        print("[OK] Monitor veritabani olusturuldu: prediction_monitor.db")

    if args.log_prediction:
        predicted, actual = args.log_prediction
        log_prediction(predicted)
        # Manuel test için hemen çöz
        conn = sqlite3.connect(MONITOR_DB)
        conn.execute(
            "UPDATE prediction_log SET actual_kp=?, is_resolved=1 WHERE actual_kp IS NULL",
            (actual,)
        )
        conn.commit()
        conn.close()
        print(f"[OK] Kaydedildi: Tahmin={predicted}, Gercek={actual}")

    if args.report:
        print_report()
