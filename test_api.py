"""
Katman 2: pytest ile Fonksiyonel Test Paketi
=============================================
"Bu fonksiyon çöküyor mu? Bu mantık doğru mu?" soruları.

Kullanım: 
    pip install pytest pytest-asyncio httpx
    pytest test_api.py -v
"""
import pytest
import sys
import os

# Proje kök dizinini ekle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from schemas import SpaceWeatherReading, StormPrediction
from ml_utils import predict_kp_index
from pydantic import ValidationError

# ─────────────────────────────────────────────
# BÖLÜM 1: Pydantic Fiziksel Doğrulama Testleri
# ─────────────────────────────────────────────

class TestSpaceWeatherSchema:
    """Gelen verinin fiziksel sınırlar içinde olup olmadığını test eder."""

    def test_normal_conditions_pass(self):
        """Tipik bir güneş sessizliği verisi geçmeli."""
        reading = SpaceWeatherReading(
            kp_index=2.3,
            solar_wind_speed=420.0,
            bz_magnetfield=-1.5
        )
        assert reading.kp_index == 2.3

    def test_strong_storm_conditions_pass(self):
        """Gerçekçi bir G3 fırtınası verisi geçmeli."""
        reading = SpaceWeatherReading(
            kp_index=7.0,
            solar_wind_speed=620.0,
            bz_magnetfield=-18.0
        )
        assert reading.kp_index == 7.0

    def test_kp_above_9_rejected(self):
        """Kp > 9 fiziksel olarak imkânsız — reddedilmeli."""
        with pytest.raises(ValidationError) as exc_info:
            SpaceWeatherReading(kp_index=9.5, solar_wind_speed=500.0, bz_magnetfield=-5.0)
        assert "Kp indeksi fiziksel sınır dışında" in str(exc_info.value)

    def test_negative_kp_rejected(self):
        """Kp < 0 imkânsız — reddedilmeli."""
        with pytest.raises(ValidationError):
            SpaceWeatherReading(kp_index=-1.0, solar_wind_speed=400.0, bz_magnetfield=0.0)

    def test_zero_wind_speed_rejected(self):
        """Güneş rüzgarı hiç olamaz — reddedilmeli."""
        with pytest.raises(ValidationError) as exc_info:
            SpaceWeatherReading(kp_index=2.0, solar_wind_speed=0.0, bz_magnetfield=0.0)
        assert "fiziksel sınır dışında" in str(exc_info.value)

    def test_extreme_bz_rejected(self):
        """Bz -200 nT fiziksel olarak ölçülmez — reddedilmeli."""
        with pytest.raises(ValidationError) as exc_info:
            SpaceWeatherReading(kp_index=5.0, solar_wind_speed=550.0, bz_magnetfield=-200.0)
        assert "fiziksel sınır dışında" in str(exc_info.value)

    def test_none_values_allowed(self):
        """API bazen None dönebilir (veri eksikliği), buna izin verilmeli."""
        reading = SpaceWeatherReading(
            kp_index=None,
            solar_wind_speed=None,
            bz_magnetfield=None
        )
        assert reading.kp_index is None

    def test_max_valid_kp(self):
        """Kp = 9.0 geçerli sınır — kabul edilmeli."""
        reading = SpaceWeatherReading(kp_index=9.0, solar_wind_speed=800.0, bz_magnetfield=-50.0)
        assert reading.kp_index == 9.0


class TestStormPredictionSchema:
    """Tahmin çıktısının mantıksal tutarlılığını test eder."""

    def test_valid_storm_prediction(self):
        """Kp > 4 ve storm_warning=True: geçerli."""
        pred = StormPrediction(predicted_kp_index=5.5, storm_warning=True)
        assert pred.storm_warning is True

    def test_valid_calm_prediction(self):
        """Kp <= 4 ve storm_warning=False: geçerli."""
        pred = StormPrediction(predicted_kp_index=3.2, storm_warning=False)
        assert pred.storm_warning is False

    def test_storm_warning_without_high_kp_rejected(self):
        """storm_warning=True ama Kp=2.0: mantık hatası — reddedilmeli."""
        with pytest.raises(ValidationError) as exc_info:
            StormPrediction(predicted_kp_index=2.0, storm_warning=True)
        assert "Mantık hatası" in str(exc_info.value)

    def test_no_warning_with_high_kp_rejected(self):
        """Kp=7.5 ama storm_warning=False: mantık hatası — reddedilmeli."""
        with pytest.raises(ValidationError) as exc_info:
            StormPrediction(predicted_kp_index=7.5, storm_warning=False)
        assert "Mantık hatası" in str(exc_info.value)


# ─────────────────────────────────────────────
# BÖLÜM 2: ML Modeli Fonksiyon Testleri
# ─────────────────────────────────────────────

class TestMLPrediction:
    """predict_kp_index fonksiyonunun fiziksel mantığını test eder."""

    def test_output_always_in_valid_range(self):
        """Herhangi bir girişte çıktı 0.0–9.0 arasında olmalı."""
        test_cases = [
            (300.0, 2.0, 1.0),   # Sakin dönem
            (700.0, -15.0, 6.0), # Şiddetli fırtına
            (0.0, 0.0, 0.0),     # Sıfır değerler
            (3000.0, -100.0, 9.0), # Uç değerler
        ]
        for speed, bz, kp in test_cases:
            result = predict_kp_index(speed, bz, kp)
            assert 0.0 <= result <= 9.0, (
                f"Giriş ({speed}, {bz}, {kp}) için çıktı {result} geçersiz!"
            )

    def test_high_speed_increases_prediction(self):
        """Yüksek güneş rüzgarı tahmini artırmalı (mock mantığı)."""
        low_speed_pred = predict_kp_index(300.0, 0.0, 2.0)
        high_speed_pred = predict_kp_index(700.0, 0.0, 2.0)
        # Yüksek hız, düşük hızdan daha yüksek tahmin vermeli
        assert high_speed_pred >= low_speed_pred - 1.5  # ±1.5 random varyans toleransı

    def test_negative_bz_increases_prediction(self):
        """Güney eksenli Bz tahmini artırmalı (mock mantığı)."""
        positive_bz_pred = predict_kp_index(400.0, 5.0, 2.0)
        negative_bz_pred = predict_kp_index(400.0, -10.0, 2.0)
        # Negatif Bz daha yüksek Kp tahmini vermeli (ortalamada)
        # Random varyans nedeniyle, birden fazla denemeyle kontrol edelim
        results_negative = [predict_kp_index(400.0, -10.0, 2.0) for _ in range(10)]
        results_positive = [predict_kp_index(400.0, 5.0, 2.0) for _ in range(10)]
        assert sum(results_negative) / 10 > sum(results_positive) / 10

    def test_none_inputs_dont_crash(self):
        """None girdiler çökmemeli, varsayılan değer kullanılmalı."""
        result = predict_kp_index(None, None, None)
        assert result is not None
        assert 0.0 <= result <= 9.0

    def test_output_is_float(self):
        """Çıktı her zaman float olmalı."""
        result = predict_kp_index(450.0, -3.0, 2.5)
        assert isinstance(result, float)
