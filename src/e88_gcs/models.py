from __future__ import annotations

from enum import Enum
from typing import Literal
from pydantic import BaseModel, Field


class FlightMode(str, Enum):
    IDLE = "IDLE"
    FREE = "FREE"
    ROUTE = "ROUTE"
    RTL = "RTL"
    HOVER = "HOVER"
    LAND = "LAND"


class AnchorType(str, Enum):
    UWB = "UWB"
    WIFI = "WIFI"
    RTK = "RTK"
    OPTICAL = "OPTICAL"


class Anchor(BaseModel):
    id: str = Field(..., min_length=1, max_length=64)
    anchor_type: AnchorType = AnchorType.UWB
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    z: float = 0.0
    sigma: float = Field(0.35, gt=0.01, le=50.0)
    # Correlação 2D<->volumetria (YOLOE na imagem + profundidade): classe, bbox 2D e tamanho 3D (m).
    class_name: str | None = None
    bbox_2d: list[float] | None = None
    size_m: list[float] | None = None


class RangeMeasurement(BaseModel):
    anchor_id: str
    distance_m: float = Field(..., ge=0.0)


class ImuSample(BaseModel):
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    gx_rad_s: float = 0.0
    gy_rad_s: float = 0.0
    gz_rad_s: float = 0.0
    alt_m: float = 0.0


class FlowSample(BaseModel):
    vx_m_s: float = 0.0
    vy_m_s: float = 0.0
    quality: float = Field(0.0, ge=0.0, le=1.0)


class GpsSample(BaseModel):
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    hdop: float = Field(99.9, ge=0.0)


class LidarPoint2D(BaseModel):
    x: float
    y: float
    z: float = 0.0


class TelemetryFrame(BaseModel):
    timestamp_ms: int
    dt_s: float = Field(0.02, gt=0.0, le=1.0)
    armed: bool = False
    mode: FlightMode = FlightMode.IDLE
    fw_version: str = "unknown"
    chip: str = "ESP32"
    imu: ImuSample = Field(default_factory=ImuSample)
    flow: FlowSample = Field(default_factory=FlowSample)
    gps: GpsSample | None = None
    ranges: list[RangeMeasurement] = Field(default_factory=list)
    # Campo legado (nome "lidar2d"): pontos 2D de obstáculo vindos dos recursos do ESP32-S3
    # (sensores + fluxo óptico opcional). NÃO há lidar no ESP32-S3.
    lidar2d: list[LidarPoint2D] = Field(default_factory=list)


class Waypoint(BaseModel):
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    alt_m: float = Field(15.0, ge=0.5, le=120.0)
    hold_s: float = Field(0.0, ge=0.0, le=60.0)
    east_m: float | None = None
    north_m: float | None = None
    up_m: float | None = None


class RcSetpoint(BaseModel):
    throttle: float = Field(0.0, ge=-1.0, le=1.0)
    yaw: float = Field(0.0, ge=-1.0, le=1.0)
    pitch: float = Field(0.0, ge=-1.0, le=1.0)
    roll: float = Field(0.0, ge=-1.0, le=1.0)


class StepScanConfig(BaseModel):
    step_deg: Literal[15.0, 22.5, 30.0, 45.0, 60.0, 90.0, 180.0] = 45.0
    dwell_ms: int = Field(350, ge=50, le=5000)
    capture_scan: bool = True


class MotorTestRequest(BaseModel):
    channel: Literal[1, 2, 3, 4]
    duty: float = Field(..., ge=0.0, le=0.40)
    duration_s: float = Field(1.5, gt=0.05, le=3.0)


class EkfConfigRequest(BaseModel):
    r_flow: float = Field(0.08, gt=1e-4, le=10.0)
    r_anc: float = Field(0.35, gt=1e-4, le=25.0)
    r_gps: float = Field(2.5, gt=1e-2, le=100.0)


class FlowConfigRequest(BaseModel):
    """Visão/mapeamento: escala da entrada do fluxo óptico (reduz o frame p/ performance)
    e fluxo óptico opcional — desligado, o mapeamento usa só SLAM de sensores (acc, giroscópio, bússola, baro)."""
    input_scale: float | None = Field(default=None, ge=0.1, le=1.0)
    optical_flow_enabled: bool | None = None


class Ps2MappingConfig(BaseModel):
    buttons: dict[str, str] = Field(
        default_factory=lambda: {
            "0": "NONE",          # Cross
            "1": "NONE",          # Circle
            "2": "NONE",          # Square
            "3": "STEP_SCAN",     # Triangle (equivale ao 'H')
            "4": "DISARM",        # L1
            "5": "ARM",           # R1
            "6": "NONE",          # L2
            "7": "MOTOR_STOP",    # R2
            "8": "MODE_FREE",     # Select/Share
            "9": "MODE_ROUTE",    # Start/Options
            "12": "STEP_LEFT",    # D-Pad Up: girar varredura p/ esquerda
            "13": "STEP_RIGHT",   # D-Pad Down: girar varredura p/ direita
            "14": "NONE",         # D-Pad Left (STEP_SCAN já está no Triângulo B3: uma função por botão)
            "15": "MODE_RTL",     # D-Pad Right
        }
    )
    axes: dict[str, str] = Field(
        default_factory=lambda: {
            "0": "ROLL",
            "1": "PITCH",
            "2": "YAW",
            "3": "THROTTLE",
        }
    )
    deadzone: float = Field(0.12, ge=0.0, le=0.45)
    step_scan_button: int = Field(3, ge=0, le=31)
