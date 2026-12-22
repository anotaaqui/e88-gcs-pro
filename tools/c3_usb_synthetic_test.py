"""Rotina de teste USB (ESP32-C3 em modo bancada): conecta a serial da base e valida
a telemetria sintetica NDJSON enviada pelo C3 para a base (controller/EKF/status).

Uso:
  python tools/c3_usb_synthetic_test.py --base http://192.168.1.183:8080 --port COM6 --seconds 10

O firmware esp32_c3_base_relay.ino gera telemetria sintetica (250 ms) quando o AP do
ESP32-S3 nao existe; quando o S3 chegar, o mesmo C3 volta a ser relay USB<->UDP.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request


def call(base: str, path: str, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(base + path, data=data,
                                 headers={"Content-Type": "application/json"},
                                 method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode("utf-8", "ignore")[:300]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://192.168.1.183:8080")
    ap.add_argument("--port", default="COM6")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--disconnect", action="store_true", help="desconecta a serial ao final")
    a = ap.parse_args()

    st, ports = call(a.base, "/api/c3/serial/ports")
    print("ports:", ports.get("ports"), "status:", ports.get("status"))
    st, res = call(a.base, "/api/c3/serial/connect", {"port": a.port, "baudrate": a.baud})
    print("connect:", st, {k: res.get(k) for k in ("ok", "error", "status")})
    if not res.get("ok"):
        return 1

    # Chama a funcao do firmware (telemetry_test) SO durante o teste; ao final desliga
    # e o C3 volta na hora ao relay normal.
    _, bench_on = call(a.base, "/api/c3/serial/send", {"cmd": "telemetry_test", "enabled": True})
    print("telemetry_test ON:", bench_on.get("sent"))
    time.sleep(0.4)

    samples = []
    t0 = time.time()
    sent_cmd = False
    while time.time() - t0 < a.seconds:
        _, s = call(a.base, "/api/status")
        _, c3 = call(a.base, "/api/c3/serial/ports")
        _, topo = call(a.base, "/api/topology/status")
        ekf = s.get("ekf") or {}
        row = {
            "t": round(time.time() - t0, 2),
            "connected": s.get("connected"), "armed": s.get("armed"), "mode": s.get("mode"),
            "chip": s.get("chip"), "fw": s.get("fw_version"),
            "alt_m": round(float(ekf.get("alt_m", 0.0)), 3),
            "yaw_deg": round(float(ekf.get("yaw_deg", 0.0)), 2),
            "roll_deg": round(float(ekf.get("roll_deg", 0.0)), 2),
            "rx": (c3.get("status") or {}).get("rx_count"),
            "c3_inbox": topo.get("c3_inbox_count"),
            "s3_telemetry": topo.get("s3_telemetry") or {},
        }
        samples.append(row)
        if (not sent_cmd) and time.time() - t0 > 1.0:
            sent_cmd = True
            _, ack = call(a.base, "/api/c3/serial/send", {"type": "cmd", "payload": {"cmd": "arm", "arm": True}})
            print("send cmd arm:", ack.get("sent"))
        time.sleep(0.5)

    fw = {x["fw"] for x in samples if x.get("fw")}
    chips = {x["chip"] for x in samples if x.get("chip")}
    alts = [x["alt_m"] for x in samples if x.get("connected")]
    yaws = [x["yaw_deg"] for x in samples if x.get("connected")]
    rx = [(x.get("rx") or 0) for x in samples]
    summary = {
        "samples": len(samples),
        "connected_frames": sum(1 for x in samples if x.get("connected")),
        "fw_versions": sorted(fw), "chips": sorted(chips),
        "alt_range_m": [min(alts), max(alts)] if alts else None,
        "yaw_range_deg": [min(yaws), max(yaws)] if yaws else None,
        "c3_rx_first_last": [rx[0], rx[-1]] if rx else None,
        "topology_s3_telemetry_chip": (samples[-1]["s3_telemetry"].get("chip") if samples else None),
        "bench": (samples[-1]["s3_telemetry"].get("bench") if samples else None),
        "links": {k: v.get("ok") for k, v in (call(a.base, "/api/topology/status")[1].get("links") or {}).items()},
        "passed": bool(alts and len(set(alts)) > 1 and len(yaws) > 0 and fw),
    }
    # Desliga a funcao de teste: C3 volta IMEDIATAMENTE a funcao de relay USB<->UDP.
    _, bench_off = call(a.base, "/api/c3/serial/send", {"cmd": "telemetry_test", "enabled": False})
    time.sleep(0.6)
    _, after = call(a.base, "/api/status")
    _, c3_after = call(a.base, "/api/c3/serial/ports")
    summary["bench_sim_off_sent"] = bool(bench_off.get("sent"))
    summary["after_off_serial_connected"] = bool((c3_after.get("status") or {}).get("connected"))
    summary["after_off_telemetry_stale_expected"] = True  # sem S3 real, telemetria para de chegar
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if a.disconnect:
        call(a.base, "/api/c3/serial/disconnect", {})
        print("serial desconectada.")
    return 0 if summary["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
