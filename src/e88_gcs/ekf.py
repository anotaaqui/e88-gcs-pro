from __future__ import annotations

import math
from dataclasses import dataclass


def _wrap_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


@dataclass
class GateResult:
    accepted: bool
    nis: float
    reason: str = "ok"


class SensorFusionEKF:
    def __init__(self, r_flow: float = 0.08, r_anc: float = 0.35, r_gps: float = 2.5) -> None:
        self.x: list[float] = [0.0] * 8
        self.p: list[float] = [1.0, 1.0, 4.0, 9.0, 9.0, 4.0, 2.0, 2.0]
        self.r_flow = r_flow
        self.r_anc = r_anc
        self.r_gps = r_gps
        self.initialized_pos = False
        self.last_nis = 0.0
        self.last_gate_ok = False

    def configure(self, r_flow: float, r_anc: float, r_gps: float | None = None) -> None:
        self.r_flow = max(1e-4, r_flow)
        self.r_anc = max(1e-4, r_anc)
        if r_gps is not None:
            self.r_gps = max(1e-2, r_gps)

    def set_position_enu(self, east_m: float, north_m: float, alt_m: float, cov: float = 1.5) -> None:
        self.x[3] = east_m
        self.x[4] = north_m
        self.x[5] = alt_m
        self.p[3] = cov
        self.p[4] = cov
        self.p[5] = max(0.5, cov * 0.5)
        self.initialized_pos = True

    def predict_imu(
        self,
        roll_deg: float,
        pitch_deg: float,
        yaw_deg: float,
        gx_rad_s: float,
        gy_rad_s: float,
        gz_rad_s: float,
        alt_m: float,
        dt_s: float,
    ) -> None:
        if dt_s <= 0.0 or dt_s > 0.5:
            return
        self.x[3] += self.x[6] * dt_s
        self.x[4] += self.x[7] * dt_s

        alpha = 0.96
        pred_roll = self.x[0] + math.degrees(gx_rad_s) * dt_s
        pred_pitch = self.x[1] + math.degrees(gy_rad_s) * dt_s
        pred_yaw = _wrap_deg(self.x[2] + math.degrees(gz_rad_s) * dt_s)

        self.x[0] = _wrap_deg(alpha * pred_roll + (1.0 - alpha) * _wrap_deg(roll_deg))
        self.x[1] = _wrap_deg(alpha * pred_pitch + (1.0 - alpha) * _wrap_deg(pitch_deg))
        yaw_err = _wrap_deg(_wrap_deg(yaw_deg) - pred_yaw)
        self.x[2] = _wrap_deg(pred_yaw + (1.0 - alpha) * yaw_err)

        alt_innov = alt_m - self.x[5]
        s_alt = self.p[5] + 0.25
        k_alt = self.p[5] / s_alt
        self.x[5] += k_alt * alt_innov
        self.p[5] *= (1.0 - k_alt)

        q_rates = [0.05, 0.05, 0.10, 0.40, 0.40, 0.10, 0.35, 0.35]
        for i in range(8):
            self.p[i] = min(100.0, self.p[i] + q_rates[i] * dt_s)

    def update_flow(self, vx_m_s: float, vy_m_s: float, quality: float) -> GateResult:
        if quality < 0.25:
            res = GateResult(False, 999.0, "low_quality")
            self._record(res)
            return res
        innov_x = vx_m_s - self.x[6]
        innov_y = vy_m_s - self.x[7]
        s_x = self.p[6] + self.r_flow
        s_y = self.p[7] + self.r_flow
        nis = (innov_x * innov_x) / s_x + (innov_y * innov_y) / s_y
        if nis > 9.21:
            res = GateResult(False, nis, "nis_gate_flow")
            self._record(res)
            return res
        k_x = self.p[6] / s_x
        k_y = self.p[7] / s_y
        self.x[6] += k_x * innov_x
        self.x[7] += k_y * innov_y
        self.p[6] *= (1.0 - k_x)
        self.p[7] *= (1.0 - k_y)
        res = GateResult(True, nis)
        self._record(res)
        return res

    def update_gps_enu(self, east_m: float, north_m: float, hdop: float) -> GateResult:
        if hdop > 5.0:
            res = GateResult(False, 999.0, "high_hdop")
            self._record(res)
            return res
        if not self.initialized_pos:
            self.set_position_enu(east_m, north_m, self.x[5], cov=self.r_gps)
            res = GateResult(True, 0.0, "init")
            self._record(res)
            return res
        r = max(self.r_gps, (hdop ** 2) * 0.6)
        de = east_m - self.x[3]
        dn = north_m - self.x[4]
        se = self.p[3] + r
        sn = self.p[4] + r
        nis = (de * de) / se + (dn * dn) / sn
        if nis > 9.21:
            res = GateResult(False, nis, "nis_gate_gps")
            self._record(res)
            return res
        ke = self.p[3] / se
        kn = self.p[4] / sn
        self.x[3] += ke * de
        self.x[4] += kn * dn
        self.p[3] *= (1.0 - ke)
        self.p[4] *= (1.0 - kn)
        res = GateResult(True, nis)
        self._record(res)
        return res

    def update_anchor_range(
        self,
        measured_dist_m: float,
        anchor_enu: tuple[float, float, float],
        sigma_m: float,
    ) -> GateResult:
        ax, ay, az = anchor_enu
        dx = self.x[3] - ax
        dy = self.x[4] - ay
        dz = self.x[5] - az
        expected_dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if expected_dist < 1e-3:
            res = GateResult(False, 999.0, "degenerate_range")
            self._record(res)
            return res
        innov = measured_dist_m - expected_dist
        r = max(sigma_m, self.r_anc) ** 2
        jx, jy, jz = dx / expected_dist, dy / expected_dist, dz / expected_dist
        s = jx * jx * self.p[3] + jy * jy * self.p[4] + jz * jz * self.p[5] + r
        nis = (innov * innov) / max(s, 1e-6)
        if nis > 6.63:
            res = GateResult(False, nis, "nis_gate_anchor")
            self._record(res)
            return res
        for idx, j in ((3, jx), (4, jy), (5, jz)):
            k = (self.p[idx] * j) / s
            self.x[idx] += k * innov
            self.p[idx] = max(0.05, self.p[idx] * (1.0 - k * j))
        res = GateResult(True, nis)
        self._record(res)
        return res

    def _record(self, res: GateResult) -> None:
        self.last_nis = res.nis
        self.last_gate_ok = res.accepted

    def state_dict(self) -> dict:
        """Estado serializavel p/ persistencia (dynamic_state)."""
        return {
            "x": [float(v) for v in self.x],
            "p": [float(v) for v in self.p],
            "r_flow": float(self.r_flow),
            "r_anc": float(self.r_anc),
            "r_gps": float(self.r_gps),
            "initialized_pos": bool(self.initialized_pos),
            "last_nis": float(self.last_nis),
            "last_gate_ok": bool(self.last_gate_ok),
        }

    def restore_state(self, data: dict) -> bool:
        try:
            if not isinstance(data, dict):
                return False
            x = [float(v) for v in data["x"]]
            p = [float(v) for v in data["p"]]
            if len(x) != 8 or len(p) != 8 or not all(math.isfinite(v) for v in x + p):
                return False
            self.x = x
            self.p = [max(0.0, v) for v in p]
            if "r_flow" in data:
                self.r_flow = max(1e-4, float(data["r_flow"]))
            if "r_anc" in data:
                self.r_anc = max(1e-4, float(data["r_anc"]))
            if "r_gps" in data:
                self.r_gps = max(1e-2, float(data["r_gps"]))
            self.initialized_pos = bool(data.get("initialized_pos", False))
            self.last_nis = float(data.get("last_nis", 0.0) or 0.0)
            self.last_gate_ok = bool(data.get("last_gate_ok", False))
            return True
        except Exception:
            return False

    def snapshot(self) -> dict[str, float | bool]:
        return {
            "roll_deg": round(self.x[0], 2),
            "pitch_deg": round(self.x[1], 2),
            "yaw_deg": round((self.x[2] + 360.0) % 360.0, 2),
            "east_m": round(self.x[3], 3),
            "north_m": round(self.x[4], 3),
            "alt_m": round(self.x[5], 3),
            "vx_m_s": round(self.x[6], 3),
            "vy_m_s": round(self.x[7], 3),
            "nis": round(self.last_nis, 2),
            "gate_ok": self.last_gate_ok,
        }
