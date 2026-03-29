"""
Katman 1: Pydantic ile Fiziksel Veri Doğrulama (Validation)
===========================================================
"Bu veri fiziksel olarak mümkün mü?" sorusunu sormak için.
"""
from pydantic import BaseModel, field_validator, model_validator
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class SpaceWeatherReading(BaseModel):
    """
    Uzay havası ölçümlerinin fiziksel sınırlarını doğrular.
    Kaynak: NOAA SWPC & NASA standart değer aralıkları.
    """
    kp_index: Optional[float]
    solar_wind_speed: Optional[float]
    bz_magnetfield: Optional[float]

    @field_validator("kp_index")
    @classmethod
    def kp_must_be_realistic(cls, v):
        if v is None:
            return v
        if not (0.0 <= v <= 9.0):
            raise ValueError(
                f"Kp indeksi fiziksel sınır dışında: {v}. "
                f"Geçerli aralık: 0.0 – 9.0"
            )
        return round(v, 2)

    @field_validator("solar_wind_speed")
    @classmethod
    def speed_must_be_realistic(cls, v):
        if v is None:
            return v
        # Güneş rüzgarı hızı normalde 250–900 km/s arasındadır.
        # Uç değerlerde (CME) 3000 km/s'ye kadar çıkabilir.
        if not (150.0 <= v <= 3000.0):
            raise ValueError(
                f"Güneş rüzgarı hızı fiziksel sınır dışında: {v} km/s. "
                f"Geçerli aralık: 150 – 3000 km/s"
            )
        return round(v, 2)

    @field_validator("bz_magnetfield")
    @classmethod
    def bz_must_be_realistic(cls, v):
        if v is None:
            return v
        # Bz manyetik alanı normalde -50 ile +50 nT arasındadır.
        # Büyük fırtınalarda -100 nT'ye kadar düşebilir.
        if not (-100.0 <= v <= 100.0):
            raise ValueError(
                f"Bz manyetik alanı fiziksel sınır dışında: {v} nT. "
                f"Geçerli aralık: -100 – +100 nT"
            )
        return round(v, 2)

    @model_validator(mode="after")
    def cross_validate_storm_logic(self):
        """
        Fizik tutarlılığı: Kp yüksekse speed veya Bz buna uygun olmalı.
        Gerçek bir G5 fırtınasında (Kp=9) güneş rüzgarı hızı genellikle
        500 km/s üzerinde veya Bz -10 nT'nin altındadır.
        """
        kp = self.kp_index
        speed = self.solar_wind_speed
        bz = self.bz_magnetfield

        if kp is not None and kp >= 7.0:
            if speed is not None and speed < 400:
                logger.warning(
                    f"⚠ Tutarsız Veri: Kp={kp} (Şiddetli fırtına) ama "
                    f"güneş rüzgarı yavaş ({speed} km/s). NOAA ile karşılaştırın."
                )
            if bz is not None and bz > 0:
                logger.warning(
                    f"⚠ Tutarsız Veri: Kp={kp} (Şiddetli fırtına) ama "
                    f"Bz pozitif ({bz} nT) — manyetik yeniden bağlanma beklenmez."
                )
        return self


class StormPrediction(BaseModel):
    """Tahmin çıktısının fiziksel doğruluğunu doğrular."""
    predicted_kp_index: float
    storm_warning: bool

    @field_validator("predicted_kp_index")
    @classmethod
    def predicted_kp_must_be_valid(cls, v):
        if not (0.0 <= v <= 9.0):
            raise ValueError(
                f"Tahmin edilen Kp geçersiz: {v}. "
                f"Model çıktısı 0.0–9.0 arasında olmalı."
            )
        return round(v, 2)

    @model_validator(mode="after")
    def warning_matches_kp(self):
        """storm_warning ile predicted_kp tutarlı olmalı."""
        if self.storm_warning and self.predicted_kp_index <= 4.0:
            raise ValueError(
                f"Mantık hatası: storm_warning=True ama predicted_kp={self.predicted_kp_index} "
                f"(<= 4.0). Fırtına uyarısı ancak Kp > 4.0 olduğunda aktif olmalı."
            )
        if not self.storm_warning and self.predicted_kp_index > 4.0:
            raise ValueError(
                f"Mantık hatası: storm_warning=False ama predicted_kp={self.predicted_kp_index} "
                f"(> 4.0). Fırtına uyarısı aktif olmalıydı."
            )
        return self
