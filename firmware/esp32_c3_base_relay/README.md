# ESP32-C3 Base Relay Firmware Reference (USB -> Laptop Base)

Conexão física:
- **USB-CDC / UART direto no laptop Base** (115200 baud, 1 JSON por linha / NDJSON).

Fluxo real:
- Recebe do laptop (`POST /api/c3/serial/connect` / `/api/s3/sync-map`): `{"type":"reference_map_sync","payload":{...}}` e encaminha ao **ESP32-S3** embarcado.
- Recebe do **ESP32-S3** e envia ao laptop via USB: `{"type":"telemetry","payload":{...}}` e `{"type":"wifi_scan","payload":{"pos":{...},"beacons":[...]}}`.
- **Não** faz varredura SoOP como base fixa.
