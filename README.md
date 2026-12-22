# E88 GCS Pro v49 (0.6.1)

## 0.6.1 — Reconhecimento de localidade com ONNX Runtime (embedding CNN)

- `place_recognition.py`: extração do embedding 1024‑d exportada para ONNX (`models/place_mobilenet_v3_small_embed.onnx`, 1 saída `embedding` já no penúltimo bloco `relu(classifier[0](avgpool(features(x))))`), executada pelo **ONNX Runtime** (`_OrtBackend`, pré‑processamento igual ao torchvision: PIL resize 256 → center crop 224 → ImageNet normalize → NCHW, TTA flip).
- Seleção automática de backend: `E88_PLACE_BACKEND=auto` (default) → **ONNX Runtime** se disponível/exportável → PyTorch → fallback vetorial (Gabor). `E88_PLACE_THREADS` limita threads (default: 1 thread em CPU ≤4 lógicos, 2 acima); `E88_PLACE_ONNX` sobrescreve o caminho do modelo.
- Acurácia: **idêntica** ao PyTorch na avaliação com 48 fotos reais de 6 locais (split 21/24 = 87,5% top‑1); equivalência de embeddings cosseno médio 0,998 (mín. 0,994).
- Performance por imagem (embed TTA 2 passadas, CPU):
  - Local 4 threads: ORT ~75 ms ≈ PyTorch ~73,5 ms.
  - **183 (i5‑2410M 2C/4T, sob carga): ORT 1 thread ≈ 63 ms** (mediana 62 ms) vs PyTorch 1.632–1.952 ms (**~26× mais rápido**). Round‑trip `/api/place/recognize` ao vivo caiu de mediana 5,8 s para ~225 ms.
- `/api/place/status` passa a informar `runtime: ort|torch|fallback`, `onnx_threads` e `onnx_model`.

## 0.6.0 — Sem navegação por SLAM visual; mapear/reconhecer + Wi‑Fi/CNN opcionais no Kalman

## 0.6.0 — Sem navegação por SLAM visual; mapear/reconhecer + Wi‑Fi/CNN opcionais no Kalman

Decisão de arquitetura: navegação usa **Kalman de sensores** (acc, giroscópio, bússola, barômetro)
+ fontes opcionais **RSSI/âncoras Wi‑Fi** e **reconhecimento visual de localidade (CNN, cosseno de embeddings)**.
SLAM visual e fluxo óptico ficam apenas para **mapear / referenciar / geolocalizar**. Não há lidar no ESP32‑S3.

- **Fluxo óptico e SLAM visual só no mapeamento**: em `vehicle_bridge.ingest_telemetry`, `update_flow`, keyframes e nuvem só rodam com `mapping_active`; fluxo óptico é opcional (`optical_flow_enabled`); desligado, mapeia só com sensores.
- **Navegação**: `GET/POST /api/nav/config` com toggles `wifi_reference` (Kalman RSSI/âncoras Wi‑Fi) e `visual_reference` (CNN de localidade), persistidos em SQLite. Status em `nav.sources` e `nav.visual_slam_navigation=false`.
- **Visão/fluxo óptico**: `GET/POST /api/vision/config` com `input_scale` (0.1–1.0; reduz o frame do fluxo p/ performance) e `optical_flow_enabled`; enviado por UDP (`vision_config`) e persistido.
- **Mapear (passos em graus)**: `POST /api/scan/step` com `step_deg`/`dwell_ms`; UI seleciona graus (15–180°) e dwell. Durante o mapeamento cada frame novo da câmera vira snapshot da localidade (embedding CNN + pose/ângulo).
- **Reconhecimento em varredura**: `POST /api/recognize/start|stop` — a cada varredura combina sensores (EKF) + fingerprint Wi‑Fi + CNN visual da galeria e funde a pose no Kalman (respeitando os toggles).
- **Hold para mapear e achar âncoras**: `POST /api/hold/map|stop` — paira, gira em graus, grava fingerprints Wi‑Fi e estima APs/âncoras (`anchors_found`).
- **Reconhecimento de localidade por snapshot (CNN leve)**: `src/e88_gcs/place_recognition.py` — MobileNetV3‑Small (penúltimo bloco 1024‑d, TTA flip) como extrator de embeddings; galeria persistida por cena em `data/place_gallery/<cena>/` (embeddings + pose/yaw). Comparação **sempre cosseno entre embeddings** (centralizados pela média da galeria), **nunca imagem raw**. `POST /api/place/capture`, `POST /api/place/recognize`, `GET /api/place/gallery`, `DELETE /api/place/gallery/{id}`, `GET /api/place/status`. Fallback vetorial (gradientes) se torch/torchvision ausente.
- **POV câmera + modelo rastreado**: em cena mapeada, câmera 3D na pose do EKF sobre a imagem real (`POV + Modelo`); `GET /api/model3d` entrega âncoras em ENU + contadores; grade some no POV.
- **SSE + WS**: `GET /api/events/stream` (SSE) empurra `status`, `model`, `wifi_soop`, `recognition`, `hold`, `place`, `vision_config`, `nav_config`; ticker no backend envia só quando algo muda. Frontend usa `EventSource` (polling HTTP só como fallback se SSE cair); WS continua para telemetria/vídeo.
- **Testes**: `tests/test_place_recognition.py`, `tests/test_new_features_api.py`, validação `tests/place_validation.py` (salas 3D sintéticas: mesma cena em ângulos diferentes vs lugares distintos).

## Correções 0.5.0 (auditoria da jornada)

- **Acesso remoto**: `apiUrl`/`wsUrl` derivam do host da página (não mais `localhost` fixo).
- **Gates de missão**: enviar/iniciar exigem origem fixada; iniciar exige link válido (`connected && !stale`); Parar missão usa ack real (`cmdLog`).
- **Comandos com feedback**: scan-step (`dwell_ms`), calibrações, diagnósticos e salvar/carregar cena logam sucesso/erro; teste de motor e reboot pedem confirmação; payload do motor corrigido para `{channel, duty, duration_s}`.
- **Nuvem incremental real**: `GET /api/map/cloud?since_seq=N` devolve só pontos com `seq > N` (+ `total`, `reset` em troca de cena). Antes o servidor ignorava `since_seq` e o cliente concatenava duplicados.
- **Faces**: mesh carrega `rev` (incrementa em qualquer correção/adição da nuvem); mesh vazia limpa a malha antiga; faces não atravessam descontinuidades verticais (`|Δz| > 4·voxel`); índice voxel é reindexado quando o ponto corrigido muda de célula.
- **HTTP opcional**: `E88_GCS_TOKEN` exige header `X-GCS-Token` em mutações (POST/PUT/DELETE/PATCH) quando definido.
- **Gamepad (W3C Standard)**: ver tabela abaixo; precedência única pacote → binding explícito → botão digital; ação duplicada é removida ao carregar; RC sai por HTTP quando o WS está caído.

## Gamepad físico → virtual (W3C Gamepad API, mapping `standard`)

Referência: <https://www.w3.org/TR/gamepad/> (DualShock/DualSense/Xbox expostos pelo navegador já remapeados para este layout). Eixos são normalizados em [−1, 1]; eixo vertical: negativo = para cima.

| Físico | Índice | Virtual (padrão) |
|---|---|---|
| Analógico esquerdo X | axes[0] | Roll (esq/dir) |
| Analógico esquerdo Y | axes[1] | Pitch invertido (cima = avançar) |
| Analógico direito X | axes[2] | Yaw |
| Analógico direito Y | axes[3] | Throttle invertido (cima = subir) |
| ✕ Cross (baixo) | buttons[0] | livre (padrão NONE) |
| ○ Circle (direita) | buttons[1] | livre |
| □ Square (esquerda) | buttons[2] | livre |
| △ Triangle (topo) | buttons[3] | Passo de scan 45° |
| L1 / R1 | buttons[4] / [5] | Disarm / Arm |
| L2 / R2 | buttons[6] / [7] | livre / Parar motores |
| Share·Create / Options | buttons[8] / [9] | Modo Livre / Modo Missão |
| L3 / R3 (clique) | buttons[10] / [11] | livres |
| D-Pad ↑ ↓ ← → | buttons[12..15] | Girar scan esq/dir; RTL no → |
| PS/Home · Touchpad | buttons[16] / [17] | livres |

Regras: uma função por botão (duplicadas são removidas ao carregar o mapeamento salvo); analógicos com precedência pacote de stick → binding eixo-a-eixo explícito → botão digital de movimento; se `navigator.getGamepads()[i].mapping !== 'standard'`, o painel marca `[MAP-NONSTD]` e usa a ordem bruta + selects de eixo do usuário.

Correções aplicadas:
- **Fixar localização persiste de verdade**: `POST /api/location/manual` e `/api/location/set` gravam em RAM + SQLite (`manual_location` + histórico) e avisam o drone; `/api/location/clear` apaga do SQLite. A subida hidrata `controller.state.ref_*` e o painel restaura inputs/marcador.
- **Estado dinâmico persistido**: EKF + grafo SLAM + nuvem + células do mapper salvam em SQLite (`dynamic_state`, throttled em telemetria, forçado em shutdown/loop-closure/load de cena) e são restaurados no boot.
- **GPS honesto**: posição derivada do EKF é publicada como `estimated_latlon` (com `gps_source`); nunca vira fix de GPS com HDOP inventado.
- **Câmera real**: além do UDP do drone, `POST /api/video/config|start|stop` puxa câmera RTSP/IP via OpenCV para o mesmo MJPEG/WS (`GET /api/video/status`). URL e estado persistem em SQLite.
- **Wi-Fi SoOP**: âncoras genéricas registradas sem erro, scan/map exigem origem definida (400 claro), observações por BSSID persistem junto das fingerprints.

Inclui:
- **PS2 / Gamepad configurável** (`/api/ps2/mapping` + painel PS2 Map com deadzone, eixos e botões).
- **Mapeamento com giro em passos** (`15°`, `22.5°`, `30°`, `45°`, `60°`, `90°`, `180°`) via tecla `H`, botão PS2 ou `/api/scan/step`.
- **POV 3D + Câmera real** com controles independentes de alpha (`Cam α` e `3D α`).
- **Gerenciador de cenas** (`/api/scenes/save`, `/api/scenes/load`, `/api/scenes`) com **relocalização por âncoras** (Gauss-Newton 3D).

## PowerShell
```powershell
python -m venv .venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\pip.exe install -e .
.\venv\Scripts\pytest.exe -v
.\venv\Scripts\uvicorn.exe e88_gcs.server:app --app-dir src --host 0.0.0.0 --port 8080 --reload
```
