# E88 GCS Pro v49 (0.9.28)

## 0.9.28 — Conexão automática: sem C3 → base direta (UDP); com C3 e S3 ausente → bridge C3; C3 = só comandos

- Prioridade automática de transporte (`_auto_pick_transport`/`_apply_auto_transport` no ticker e em `/api/e88/ligar`): **sem C3 presente → direto da base (UDP)**; **com C3 conectado e S3 desconectado → bridge C3** (se houver rede do drone salva); **com C3 em S3 relay (S3 presente) → comandos pela base (UDP) e telemetria pelo C3/S3**.
- **Bridge C3 = somente comandos**: firmware não repassa vídeo nem telemetria do drone (descarta respostas UDP); o modo S3 continua relay de telemetria/mapa. `telemetry_test` continua função embarcada só de teste (nunca liga sozinha).
- Nada foi removido da interface: funções continuam no **⚙ Avançado** recolhido; controle principal segue simples (⏻ LIGAR/PAREAR → ▲ SUBIR / LIGAR MOTOR), com as 3 linhas ✅/❌ e instruções.

## 0.9.27 — Controle simples (igual ao controle físico): LIGAR/PAREAR → SUBIR, Avançado recolhido

- Janela principal do **Controle E88** agora é só o controle: 2 sticks, **⏻ LIGAR / PAREAR** (faz tudo: conecta C3, configura bridge com a rede salva, espera conectar, liga o link via C3 ou UDP, arma/FREE, calibra giro 0x80 → destrava hélice 0x40), **🔓 DESTRAVAR HÉLICE**, **▲ SUBIR / LIGAR MOTOR** (pulso de throttle 1,3 s), **▼ POUSAR**, **■ EMERGÊNCIA** e Trim ▲/▼ frente/trás. Status único em português.
- Tudo o mais (perfil/host/porta/gear, transporte, bridge C3/scan/telemetria, extras Câmera/Headless/Alt/Flip/Stop, trim roll/yaw, leitura de stick, mapeamento teclado/gamepad) foi para a janela **Avançado**, recolhida por padrão (layout v5).
- `POST /api/e88/ligar`: botão único de partida; a rede do bridge fica persistida (`c3_bridge_config`) e a base reenvia sozinha ao C3 após reboot/flash.
- **C3 USB estável**: firmware descarta linhas grandes (vídeo/telemetria) quando a USB está cheia (nunca bloqueia) e a base não segura o lock durante o write (timeout 0,15 s, sem derrubar a serial).
- **Correção de estado**: o link nativo persiste ligado entre restarts; `/api/unlock` e `/api/e88/ligar` sempre armam/FREE.

## 0.9.26 — Botão 🔓 DESTRAVAR HÉLICE + ligar/Parear em ordem + link persiste entre restarts

- Novo botão **🔓 DESTRAVAR HÉLICE** no controle virtual (e tecla **U** / mapeável): `POST /api/unlock` — arma o controle (`ARMED`/`FREE`) e envia o flag nativo **unlock 0x40 por 800 ms** sem decolar; depois é só empurrar o throttle para cima.
- **⏻ LIGAR / PAREAR** agora manda **calibrate_gyro 0x80 (650 ms) → unlock 0x40 (800 ms)** — evita a calibração cancelar o unlock das hélices.
- O link nativo E88 **persiste ligado** no boot (config `enabled` salva no banco é restaurada; antes todo restart forçava `enabled=False` e o controle parava de mandar comandos). O endpoint `/api/unlock` e `/api/start` sempre colocam em `FREE` e armam.
- Corrige o sintoma "para toda hora": após restart o link direto UDP/bridge continua ativo e os sticks/trim passam a ser aceitos após Destravar/ LIGAR-PAREAR.

## 0.9.25 — Ligar/Parear: calibrar giro (0x80) ANTES do unlock de hélice (0x40) + rearmar sempre

- Ordem corrigida na sequência do **⏻ LIGAR / PAREAR**: `calibrate_gyro` (650 ms, luzes piscando → sólidas) e depois `unlock` (800 ms, libera as hélices); antes o unlock vinha antes e a calibração podia travar os motores de novo.
- O endpoint `/api/start` sempre arma (`armed=True`) e volta ao modo `FREE`, mesmo se o controle estava em `RTL`/`IDLE` — sticks/trim/direcional só são aceitos armado em FREE/IDLE/HOVER. Com o link direto UDP ativo (`tx > 0`), os flags 0x80/0x40 saem direto para `192.168.1.1:7099`.

## 0.9.24 — Pareamento correto do E88 Pro 9 bytes: UNLOCK (0x40) + calibrar giro (0x80)

- O protocolo Wi‑Fi UFO/E88 Pro 9 bytes tem o flag **0x40 = unlock motor** (o “botão do controle com as luzes piscando”): o **Ligar/Parear** agora manda **unlock 0x40 (800 ms) → calibrate_gyro 0x80 (650 ms)** e arma o controle (`ARMED`/`FREE`) — antes só mandava calibrar giro, então o drone não destravava os motores e os sticks ficavam sem efeito.
- `unlock` incluído nas capabilities do perfil `e88pro_7099_legacy9` e em `LEGACY_FLAGS`; takeoff/land/etc continuam 320 ms. C3 bridge + link nativo seguem enviando os frames via USB.
- Lembrete: após restart da base o controlador volta `DISARMED/IDLE`; clique **⏻ LIGAR / PAREAR** antes dos sticks (e o link E88 precisa estar LIGADO via bridge C3).

## 0.9.23 — C3 reconecta sozinho no drone + serial USB tolerante a timeout de escrita

- O C3 guarda a rede do drone na NVS (`WIFI-UFO-042e4a`, host/porta/vídeo) e, no modo bridge, tenta reconectar a cada ~8 s enquanto o drone estiver desligado; ao religar o drone ele volta para `CONECTADO` (OLED `BRIDGE / CONECTADO` + IP) sem precisar reconfigurar. Se o S3 reaparecer, no boot o C3 prioriza o AP `E88-S3-SYNC`.
- `Esp32C3SerialBridge.send_packet`: **timeout de escrita não derruba mais a serial** (C3 ocupado em Wi‑Fi/scan enchia o buffer USB e marcava `connected=False`/`Write timeout`); agora descarta o buffer de saída e continua conectado, retomando no próximo tick. `write_timeout=0.35 s`.
- Link E88 via bridge permanece ligado na base; quando o C3 reconecta no drone os frames voltam automaticamente (deadman + trim continuam).

## 0.9.22 — Trim no controle virtual (frente/trás, roll, yaw, reset) aplicado aos frames E88

- Botões de **Trim** no controle virtual: **Trim ▲ Frente**, **Trim ▼ Trás**, Trim ◀/▶ (roll), Trim ↺/↻ (yaw) e **Trim reset**, com leitura `Trim P/R/Y/T` ao lado. Cada clique ajusta ±0,02 (como o trim do controle físico).
- O trim deixou de ser só API: `E88NativeLink` aplica o trim ao **neutro dos frames nativos** (soma nos eixos antes de converter para byte; clamp ±1), então o drone compensa deriva/anda levemente na direção do trim. Persistido no banco (`trim`) e reaplicado no boot; `GET /api/trim` e `POST /api/trim` devolvem `trim` e `native_trim`.
- Trim também mapeável no teclado/gamepad na janela de configuração (padrão: PageUp/PageDown frente/trás, Insert/Delete roll, Home/End yaw, Backspace reset).

## 0.9.21 — Conectar em 1 clique no bridge C3 (selecionar rede → Conectar → link E88 automático)

- Botão **Conectar** na janela de configuração: usa a rede escolhida no seletor **Redes vistas pelo C3** (ou o SSID digitado), conecta a serial COM6 automaticamente, manda `bridge_config`, aguarda o C3 ficar `CONECTADO` (até 20 s, aparece no OLED e no front) e em seguida **liga o link E88 com transporte Bridge C3 USB** automaticamente (perfil/host/porta/gear/deadman atuais).
- Ao abrir a janela de configuração o C3 é conectado sozinho e, se não houver lista de redes, um scan é disparado automaticamente (atualiza a cada 20 s se vazio).
- Mensagens de estado no campo **Envio** e no console (conectando, conectado com IP, link ligado; ou falha de senha/rede).

## 0.9.20 — Bridge C3 com scan de Wi‑Fi do drone + duas janelas visíveis

- Janela **Controle E88 — Configuração & Mapeamento** agora abre visível ao lado do controle (layout v4; botões ⚙ E88 Config no topo e ⚙ Config/Mapeamento no controle).
- **Scan Wi‑Fi pelo C3**: `POST /api/c3/bridge/scan` manda o firmware escanear (`WiFi.scanNetworks`) e devolver `bridge_wifi_list`; o resultado aparece em `/api/c3/bridge/status` (`wifi_nearby`) e no seletor **Redes vistas pelo C3** (SSID, dBm, aberta/🔒), com botão **Escanear Wi‑Fi (C3)**. Ao escolher, preenche o SSID do drone (auto-seleciona rede com E88/WIFI/UAV/DRONE/PRO).
- Fluxo bridge: **Escanear Wi‑Fi (C3)** → escolher o AP do drone → senha (vazia se aberta) → **Conectar C3 ao Wi‑Fi do drone** → **Ligar link E88** com transporte **Bridge ESP32-C3 USB** (opcional; padrão continua base direto via UDP). O status (`bridge_status`/OLED) mostra o papel e o estado (BRIDGE/CONECTANDO/CONECTADO/AGUARDA CFG).

## 0.9.19 — OLED de status no ESP32-C3 (probe I²C automático, 72×40 e 128×64)

- Firmware do C3 agora detecta e usa o OLED onboard (**SSD1306 I²C, 72×40 na placa 0.42" com SDA GPIO5 / SCL GPIO6 e offset de coluna 28**, ou 128×64 em 4/5 e outros pares comuns: 5/6, 4/5, 8/9, 6/7, 1/2, 20/21, 3/4; endereços 0x3C/0x3D).
- Status no OLED em 4 linhas: versão (`C3 0.9.19`), **papel** (`BRIDGE` / `S3 RELAY` / `TESTE` / `INIT`), **estado atual** (`CONECTADO`, `CONECTANDO`, `AGUARDA CFG`, `DESCONECT`, `S3 OK`, `250MS`) e IP ou contadores `T<n> R<n>` alternando a cada 2,5 s. Em 128×64 usa os mesmos rótulos longos (`TELEMETRIA TEST`, `BRIDGE E88`, etc.).
- `bridge_status` (e `/api/c3/bridge/status`) reporta `oled`, `oled_pins`, `oled_size`, `oled_addr`, `tx`, `rx`; o firmware atualiza o OLED a cada 500 ms e imediatamente em cada mudança de estado/teste.

## 0.9.18 — Controle E88 em duas janelas

- **Controle E88 — Simulado** (janela compacta, padrão): só o controle — status/LED do link, 2 joysticks, botões ⏻ LIGAR/PAREAR, ▲ DECOLAR, ▼ POUSAR, ■ EMERGÊNCIA, Pairar/RTL/Calib., Câmera/Headless/Alt. hold/Flip/Stop flight/Neutro e leitura de stick/envio.
- **Controle E88 — Configuração & Mapeamento** (segunda janela, abre pelo botão ⚙ Config / Mapeamento no controle ou ⚙ E88 Config no topo): perfil/host/porta/gear, transporte (direto da base — padrão — ou bridge C3 USB), Wi-Fi do drone e portas UDP do bridge, conectar C3, teste de telemetria do firmware, lista de vínculos de teclado/gamepad (no banco).

## 0.9.17 — ESP32-C3 base relay com função de teste de telemetria embarcada + telemetria USB na base

- **Firmware `firmware/esp32_c3_base_relay/esp32_c3_base_relay.ino`**: relay USB-CDC NDJSON ↔ UDP 4210 do S3, com a **função de teste de telemetria embutida no próprio firmware** (`telemetryTestToggle`/`telemetryTestStep`), acionada por comando `{"cmd":"telemetry_test","enabled":true}` e desligada por `enabled:false` — nunca liga sozinha e, ao desligar, o C3 volta **imediatamente** à função de relay. Enquanto ligada, emite telemetria sintética NDJSON (250 ms, mesmo formato do S3: timestamp_ms/dt_s/armed/mode/imu/flow/gps/ranges) e responde comandos com `command_ack` (`bench_sim`). Sem S3, o C3 fica em relay aguardando o AP `E88-S3-SYNC`.
- **Base**: `_on_c3_serial_packet` agora converte `telemetry` vindo do C3 (S3 real ou função de teste) em `TelemetryFrame` e alimenta o controller/EKF (status conectado, chip, firmware, altitude/atitude/rumo); `POST /api/c3/serial/send` envia uma linha NDJSON qualquer ao C3 (usado para chamar `telemetry_test`).
- **Rotina de teste**: `tools/c3_usb_synthetic_test.py --base http://192.168.1.183:8080 --port COM6` conecta a serial, chama `telemetry_test` ON, valida ~10 s de quadros (conectado, chip ESP32-C3, altitude/rumo variando, rx do C3, s3_telemetry na topologia, envio de `arm` com ack), desliga a função (`enabled:false`) e confirma que o C3 segue conectado em modo relay.
- **Bridge C3 opcional (quando o S3 estiver ausente) vs base direta (padrão):** o link nativo E88 ganhou `transport: "udp"` (padrão — base conectada direto no Wi-Fi do drone e mandando UDP) e `"c3"` (opcional — comandos e vídeo pelo USB do ESP32-C3 bridge). No painel Controle E88: seletor **Transporte dos comandos**, campos do Wi-Fi do drone (SSID/senha), portas UDP de comando e vídeo, botão **Conectar C3 ao Wi-Fi do drone** (`POST /api/c3/bridge/config`) e **Teste telemetria C3** (chama a função `telemetry_test` do firmware). O C3 conecta no AP do S3 quando presente; ausente, vira bridge no AP do drone: `udp_tx`/`udp_rx` (hex) para comandos e respostas e `video_rx` para vídeo (o parser da base trata JPEG/E88F/telemetria como se viesse por UDP). Endpoints `GET /api/c3/bridge/status`, `POST /api/c3/bridge/config`.

## 0.9.16 — Painel próprio “Controle E88” com a GUI do controle

- O Controle E88 deixou de ficar escondido dentro de uma aba do painel Controle & Subsistemas e virou uma **janela própria “Controle E88 — Simulado”** no workspace, aberta por padrão em destaque (e botão **🎮 Controle E88** na barra superior + botão Recolher).
- **GUI do controle:** corpo do controle com logo E88 PRO, LED de link, dois joysticks grandes (150 px) arrastáveis — esquerdo Throttle/Yaw, direito Pitch/Roll — e botões no formato do controle: **⏻ LIGAR / PAREAR**, **▲ DECOLAR**, **▼ POUSAR**, **■ EMERGÊNCIA**, mini fileira Pairar/RTL/Calib., e Câmera/Headless/Alt. hold/Flip/Stop flight/Neutro. Extras por perfil (Lock/Unlock/entrar-sair Wi-Fi) aparecem abaixo conforme as capabilities.
- Configuração do link nativo (perfil/host/porta/gear/deadman/permitir voo) no topo do painel, com LED LINK ON/OFF e contagem tx/rx. Mapeamento de teclado/gamepad continua salvo no banco (`/api/e88/remote/bindings`).

## 0.9.15 — Aba “Controle E88” simulado (sticks + botões + teclado/gamepad no banco) e Ligar/Parear

- **Aba Controle E88** no painel Controle & Subsistemas: dois sticks virtuais (arrastar com mouse/toque; esq = Throttle/Yaw, dir = Pitch/Roll), botões de ação do protocolo (🔘 Ligar/Parear, Decolar, Pousar, Pairar, RTL, Emergência, Calib. Giro, Headless, Câmera, Flip, Alt. hold, Stop flight — habilitados conforme o perfil/capabilities) e configuração do link nativo (perfil/host/porta/gear/deadman/permitir voo).
- **Teclado e gamepad remapeáveis por função**, salvos no **banco SQLite** (`kv_store` chave `e88_remote_bindings`; `GET/POST /api/e88/remote/bindings`), não no navegador. Padrão teclado: W/S throttle, A/D yaw, setas pitch/roll, 1 Ligar/Parear, 2 Decolar, 3 Pousar, 4 Pairar, E Emergência, G Calib. Giro, H Headless, C Câmera, F Flip, T Alt. hold, X Stop flight, R RTL. Padrão gamepad: stick esq throttle/yaw, stick dir pitch/roll, Start=9 Ligar/Parear, △=3 Decolar, ✕=0 Pousar, ○=1 Pairar, □=2 Emergência, Select=8 Calib. Giro. Botões “Tecla”/“Gamepad” capturam a próxima tecla/botão/eixo. Enquanto a aba E88 está ativa, o gamepad não conflita com o mapeamento PS2.
- **Ligar/Parear (`POST /api/start`)**: simula o botão do controle com as luzes piscando — arma + modo FREE no link JSON e executa a sequência do perfil nativo (wifi8: entrar em controle Wi-Fi + unlock + calibrar giro; gl21: calibrar giro + altitude hold; legacy9: calibrar giro). Depois é só empurrar o direcional para cima (stick ou botão ▲ Subir / tecla W / stick esquerdo p/ cima) para decolar.
- **Direcional na tela (`POST /api/rc/pulse`)**: botões ▲ Subir, ▼ Descer, ↺/↻ Yaw, ⬆/⬇ Pitch, ◀/▶ Roll seguram o eixo por 0,6 s e voltam ao neutro; painel de missão ganhou botões Decolar/Pairar/Pousar/Emergência e bloco “Iniciar / Direcional”.
- `POST /api/rc` agora também alimenta o link nativo E88 quando habilitado (e garante neutro se o RC for rejeitado por não estar armado).

## 0.9.14 — Ciclo completo de comandos (arm → decolar → voo → pousar/emergência) + protocolo nativo E88

- **Endpoints de ciclo de voo:** `POST /api/takeoff` (exige ARM; `alt_m`; envia `{"cmd":"takeoff","alt_m":...}` e entra em HOVER), `POST /api/land` (`{"cmd":"land"}`, modo LAND), `POST /api/hover`, `POST /api/rtl`, `POST /api/emergency_stop` (corta motores, desarma, modo IDLE; sempre permitido, com aviso de queda), `POST /api/scan/stop`. Botões **Decolar, Pairar, Pousar, Emergência** no painel de missão + ações PS2 (`takeoff_hover`, `hover_now`, `land_now`, `emergency_stop`).
- **Catálogo de comandos:** `GET /api/commands` lista tudo que a base sabe enviar (pré-voo, decolagem, voo, missão, pouso, segurança, nativo) com endpoint, corpo e payload UDP (`cmd`/JSON) e ação nativa correspondente.
- **Correção do RC:** `set_rc` aceita armado em IDLE/FREE/HOVER (antes exigia FREE, mas o painel manda IDLE em “Livre” e o estado inicial é IDLE — o RC era rejeitado antes de decolar). `set_mode` não zera mais o RC em HOVER/IDLE.
- **Protocolo nativo E88 (`src/e88_gcs/e88_native.py`):** portados os perfis `e88pro_7099_legacy9` (9 bytes), `e88pro_7099_gl21` (21 bytes) e `wifi_8k_8090` (8 bytes) do e88-pro-bridge, com `wifi_uav20_experimental` bloqueado para voo. Link UDP em thread na taxa do perfil com eixos normalizados, deadman (300 ms → neutro), heartbeat do perfil e ações binárias: takeoff, land, emergency_stop, flip, headless on/off, return_home, calibrate_gyro, altitude_hold on/off, camera_front/bottom, stop_flight, lock/unlock, enter/exit_wifi_control. Endpoints `GET /api/e88/native/status`, `POST /api/e88/native/config` (perfil/host/porta/gear/deadman/`allow_flight_commands`; desligado por padrão e não sobe sozinho após restart), `POST /api/e88/native/action`, `POST /api/e88/native/rc`, `POST /api/e88/native/stop`. Os endpoints de ciclo (`takeoff/land/hover/rtl/emergency_stop`) também disparam a ação nativa quando o link está habilitado.
- **Firmware ESP32-S3 (`firmware/esp32_s3_drone_soop/esp32_s3_drone_soop.ino`):** parser JSON sem biblioteca nova para todos os comandos da base (arm, mode, takeoff, land, hover, rtl, emergency_stop, motor_stop_all, rc, scan_step, scan_stop, nudge_right, hold, route_upload/start/stop, motor_test/start_all, cal_imu/mag, diag_flow/baro_gps, trim, ekf_config, origin_set/clear, pair_bind, vision_config, fw_reboot, anchors, anchors_bbox, reference_map_sync), com `command_ack` e telemetria 1 Hz (armed/mode/rc/scan/bbox_refs) para a base via C3.
- **Limpeza dos dados de simulação na 183:** removidos malha densa, nuvem/EKF (`dynamic_state`), local manual, histórico, RTSP de teste, galeria/cena de teste e logs; malha/nuvem/âncoras em zero para o hardware real.

## 0.9.13 — Slider 3D controla o cenário 3D sobre a câmera

- O slider **3D** regula a opacidade do canvas WebGL inteiro (`povThree` — grid, drone, bússola, rotas, âncoras, nuvem e malha) sobre a imagem da câmera, inclusive em **0** (só câmera). O slider **Cam** regula a imagem da câmera. Antes o `|| 0.88` prendia o zero no padrão.

## 0.9.12 — Slider 3D do modelo com alpha real (0..1)

- O slider **3D** agora aplica opacidade à nuvem de pontos e à malha densa em tempo real (`alpha3dValue` + `apply3dAlpha`), inclusive em **0** — antes o `|| 0.88` transformava zero no padrão e a malha não era afetada. Só cai em 0,88 se o valor não for numérico.

## 0.9.11 — Follow: lock imediato, snap YOLOE assíncrono e LK em JPEG

- `/api/follow/lock` responde na hora (~70 ms): caixa por ponto + LK/Kalman no frame atual; o snap YOLOE (classe/tamanho/centro, via offset do clique) roda no worker `_follow_yolo_worker` e a re-detecção periódica não bloqueia mais o ticker.
- Corrige o `ValueError` (`array or frame`) que dava HTTP 500 no lock e o limite de erro do LK (3,0 → 12,0) que rejeitava JPEG e caía em COAST. Medido no simulador UDP: 97% TRACKING, erro médio 1,7 px.

## 0.9.10 — Follow clássico único (sem toggle de melhorias)

- Removidos o checkbox "Melhorias", o endpoint `/api/follow/config` e o pacote experimental (grade/inliers, Kalman com aceleração, template): o clássico venceu no bench, então o tracker é único — LK de cantos + mediana + Kalman CV + re-detecção YOLOE.

## 0.9.9 — Follow anti-perda: clássico + YOLO por padrão, melhorias como opção A/B

- Checkbox **Melhorias** (padrão desligado): pacote experimental do tracker (LK em grade+inliers guiados, Kalman com aceleração, R adaptativo, template no coast). No bench de oclusão ele perdeu para o clássico (erro médio 94 vs 22 px; a grade inclui pontos do fundo e o Kalman com aceleração estoura no coast), então o follow roda **clássico + re-detecção YOLOE** por padrão — a opção fica para comparação.
- Guardas nos dois modos: lock por ponto só aceita re-detecção YOLOE com IoU ≥ 0,20 contra a caixa prevista; caixa do lock por ponto menor (150×110).

## 0.9.8 — Follow com a base ligada (travar e seguir objeto na câmera)

- Botão **🎯 Travar alvo** no painel 3D/câmera: arma o clique; o clique na imagem trava o objeto (detecção YOLOE sob o clique ou caixa por ponto, com conversão correta da imagem `object-fit: cover`).
- **Tracker na base** (`src/e88_gcs/follow_tracker.py`): pontos Lucas-Kanade dentro da caixa (mediana do deslocamento + escala limitada) fundidos num Kalman 2D (centro+velocidade); na oclusão faz **coast** sem re-semeear no fundo e re-detecta com YOLOE (gate alarga com o coast, máx 1×/s). Caixa sobre a câmera muda de cor por estado (verde TRACKING, laranja COAST, vermelho LOST).
- **Controlar** (checkbox, desligado por padrão): a base manda RC — yaw proporcional ao erro horizontal (zona morta), pitch frente/trás para manter o tamanho aparente do lock; roll/throttle zerados. Comando manual do operador (qualquer eixo) desliga o controle do follow imediatamente.
- **Soltar** libera o alvo e zera o RC. Follow autônomo no ESP32-S3 foi descartado: sem técnica embarcada robusta o bastante para alvo em movimento, o follow fica só com a base ligada.

## 0.9.7 — YOLOE com 41 classes

- Classes adicionadas ao modelo (`models/yoloe-26n-seg.onnx` + prompts): `fogão, móvel, armário, pia, garrafa, geladeira, tomada, bancada, lustre, lâmpada, sofá, laptop`, além das 29 anteriores. Backup do modelo de 29 classes em `models/yoloe-29classes_backup.*`.

## 0.9.6 — Orbit com posição do drone, bússola 3D e mostrador de eixos

- No modo Orbit/Top-Down, a pose atual da câmera-drone (EKF: leste/norte/altitude + yaw/pitch/roll) é mostrada sobre o modelo com eixos do corpo, rótulo DRONE e linha até o centro; no POV o marcador é oculto (a câmera é o próprio drone).
- **Bússola 3D** no modelo: anel cardinal no solo sob o drone (N/NE/E/SE/S/SO/O/NO) + agulha do rumo.
- **Mostrador de eixos** no canto do painel 3D: tripé X/Y/Z do mundo projetado na vista atual + vista dominante (TOPO/BAIXO/LADO/FRENTE). Sem horizonte artificial no painel 3D.

## 0.9.5 — Correção das faces invisíveis na tela

- O frontend desenhava cada face com os índices literais `[0,1,2]` em vez dos índices reais (`[q[0],q[1],q[2]]`): toda a malha era repetida a partir dos 3 primeiros vértices (patch de ~3 cm), então só os cloud points apareciam e desligar a nuvem não deixava nada. Corrigido (triângulos e quads pelos índices reais da face).

## 0.9.1 — Faces persistidas e visíveis ao abrir o app (correção)

- **Malha densa persistida** em `data/dense_mesh.json.gz` (`DenseSurfaceBuilder.serialize_state/restore_state`), salva junto do estado dinâmico (ticker, frames do depth/par, shutdown) e restaurada no startup — as faces sobrevivem ao restart sem remapear. Carregar cena limpa a malha e persiste o vazio.
- **Persistência da nuvem corrigida:** implementados `SensorFusionEKF.state_dict/restore_state` (não existiam; `dynamic_state_dict()` lançava `AttributeError` e a persistência falhava em silêncio) e restore por seção em `restore_dynamic_state`. O ticker chama `_maybe_persist_dynamic()` a cada ciclo (throttle 5 s), então mapeamento só via API também persiste.
- **Frontend:** Faces ligada por padrão ao abrir (botão verde + fetch automático da malha), toggles Nuvem/Faces e POV+Modelo buscam os dados ao ligar (`refreshMapData`), malha com opacidade 0,85.
- Verificado na 183: após remapear e reiniciar, nuvem (743 pts) e malha (57.039 faces) restauradas; ao recarregar a página, Faces já nasce ligada e a malha é buscada automaticamente.

## 0.9.0 — Melhorias validadas no KITTI: grade densa, FOV configurável, YOLOE em tiles + 29 classes, volumetria por cluster e vetores de bbox para o ESP32‑S3

- **Baseline calculada pela lógica da aplicação e usada em todas as inferências** (par pseudo‑estéreo): `estimate_baseline(pose1, pose2)` a partir das poses do EKF (Kalman + fluxo óptico + barômetro) fundida com o comando; o valor derivado alimenta profundidade binocular, escala do monocular, nuvem/malha e volumetria. Sem baseline declarada do repositório.
- **Grade densa:** `sample_step_px` padrão **4**, `max_depth_m` padrão **50**, `DenseSurfaceBuilder(voxel_m=0.06)` e aresta do binocular **1,0 m** (no KITTI: pontos 97–1086 → 879–9946, faces 44–774 → 962–14265).
- **FOV configurável na UI** (aba FW/EKF: FOV da câmera + profundidade máx), persistido via `/api/depth/config` — no KITTI, FOV 81,4° da câmera do par levou a razão GT/pred a 0,992 (era 0,808 com 70°).
- **YOLOE em tiles para panoramas:** imagem com proporção > 1,6 usa tiles de 512 px sobrepostos + NMS (`YoloeAnchorFinder.detect`); a 960 o ONNX exportado a 640 não detecta. No KITTI, recall de bbox 2D subiu de 5,1% (single 0,35) para 20,5% (tiles 0,25).
- **29 classes no YOLOE** (`models/yoloe-26n-seg.onnx` + `yoloe-26n-seg.prompts.json`): as 19 anteriores + `meio-fio, parede, linha dupla de pista, linha simples de pista, janela, lixeira, banco de praça, mesa, telhado, rua` (`porta`/`muro` já existiam). No mesmo banco KITTI, das novas só `rua` foi detectada (13×); as demais ficaram em 0 a conf ≥0,25.
- **Volumetria por cluster de profundidade** em `fix_anchors`: recorte pela mediana de norte ± máx(1,2 m, 35%) + AABB percentis 5–95 (no KITTI: erro de localização mediano 6,44 m → **0,45 m**; volume pred/GT mediano ×5,17 → ×0,30, subestimando por usar só a superfície visível).
- **ESP32‑S3 embarcado — só vetores de bbox:** `GET /api/esp32/bbox-refs` devolve apenas `[minE,minN,minU,maxE,maxN,maxU]` (m, ENU) das âncoras com volumetria (+ meta mínima id/classe por índice), sem nuvem/malha/imagens; `POST /api/esp32/send-bbox-refs` envia `{"cmd":"anchors_bbox"}` por UDP e pela fila C3; o sync `/api/s3/sync-map` inclui `bbox_refs`. Firmware (`esp32_s3_drone_soop.ino`): `pollBboxRefsUdp()` guarda até 64 vetores em `bboxRefs[64][6]` (referência/obstáculo para voo autônomo), sem biblioteca nova.
- **Testes:** `tests/test_v09_improvements.py` (tiles+NMS, cluster de volumetria, vetores ESP32); suíte local 55 passed (2 falhas pré‑existentes).
- **Reversão:** estado anterior à v0.9.0 salvo na tag **`v0.8.1-base`** (= commit `0c740f2`).

## 0.8.1 — Correção da malha densa no par pseudo‑estéreo (grade do matcher × imagem original)

- `disparity_to_points` passou a gravar `gu`/`gv` (célula na grade do matcher, ex.: nrs‑edge 640×480) além de `u`/`v` na imagem original (usados pela máscara do YOLOE); `DenseSurfaceBuilder.add_frame` usa `gu/gv` quando presentes.
- Antes, em imagens fora da proporção 640×480 (ex.: retrato 650×1000 do Flickr1024), a grade em coordenadas originais não era adjacente ao passo do matcher e a malha densa saía com 0 faces; agora gera faces normalmente (ex.: Flickr1024 #12 paisagem → 990 faces; #21 rua → 2.279 faces). Validado em 13 pares outdoor (Flickr1024/Holopix50k) sem baseline/EKF: ORB aprovou os 7 pares Flickr1024 (paralaxe horizontal 2–122 px) e rejeitou os Holopix50k (paralaxe ~0–5 px/reversa); nrs‑edge 95–100% denso vs SGBM 29–64% em ~1 s vs ~0,2 s.
- Testes: suíte local 52 passed (2 falhas pré‑existentes).

## 0.8.0 — Mapeamento por passo em PAR (pseudo‑estéreo) com baseline EKF/Kalman + fluxo óptico; monocular como padrão, binocular (beta) com baseline estimada

- **Captura por passo em par** (`POST /api/mapping/pairs/start|stop`, `GET /api/mapping/pairs/status`): a cada passo configurado, o GCS faz **captura 1 → desloca para a direita (`pair_move_right_m`, default 12 cm) → captura 2 → processa o par → gira `step_deg`** (8 pares a 45°, 12 a 30°). Substitui o polling de 0,4 s no mapeamento em pares (`_pair_mapping_loop` event‑driven; ticker antigo fica suspenso durante a sessão de pares). Eventos SSE `pair_step` e status `pair_mapping`.
- **Baseline sem câmera estéreo nem baseline declarada** (`pair_depth.py`): diferença de pose do EKF (Kalman fundindo acc/giro + fluxo óptico + barômetro + bússola) no referencial da câmera 1, fundida com o deslocamento comandado (prior 30%) e com `sigma_m`; gates de rotação entre capturas (`pair_max_rotation_deg`), baseline mínima (`pair_min_baseline_m`), componentes laterais e validação por imagem (ORB: paralaxe horizontal `dx>0` e desalinhamento vertical baixo). Rotação residual entre capturas compensada por homografia `K·ΔR·K⁻¹` antes da disparidade.
- **Monocular (padrão)**: o DA V2 Small (image‑to‑depth ONNX) continua gerando o mapa denso, mas a **escala métrica vem do par** (`calibrate_mono_scale`): ajuste afim robusto em inverse‑depth `1/z = a·disp_mono + c` ancorado na profundidade estéreo `z = fx·b/d` do par — substitui a calibração pelo piso (que fica só como fallback legado do endpoint single‑frame). Profundidade do vaso no par de teste: 2,23 m (mono escalado pelo par) vs 2,38 m (binocular), antes 1,02 m com escala só razão.
- **Binocular (beta)**: usa o par de capturas como pseudo‑estéreo (sem split SBS e sem `binocular_baseline_m` declarada): disparidade do par → `z = fx·b/d`; `GET/POST /api/depth/config` ganhou `pair_move_right_m`, `pair_settle_ms`, `pair_matcher`, `pair_min_baseline_m`, `pair_max_rotation_deg`; default `source = model` (monocular).
- **Disparidade do par com melhor precisão/tempo**: `PairStereoMatcher` usa **nrs‑edge** (LiteAnyStereo v2‑S, 6,04 M params, ONNX fp32 24,4 MB Apache‑2.0, `models/nrs-edge_w640h480_fp32.onnx`) como padrão `auto`/`nrs_edge` — no Middlebury Adirondack: EPE 0,58 px / bad‑2 20,5% vs SGBM 8,73 px / 52,9% (FFS bp2 é melhor: 0,27 px/5,4%, porém ~40 s CPU contra ~1,2 s do nrs‑edge na 183); fallback automático para SGBM (57 ms) se o modelo faltar. Tempos medidos na 183 (2 threads): nrs‑edge ~1,2–1,3 s; DA V2 Small 280 px ~0,84 s.
- **Endpoint de teste/bench**: `POST /api/depth/process_pair` recebe `image1_b64`, `image2_b64`, `baseline_m`/poses opcionais, `source` e `matcher`; retorna baseline/sigma, validação de movimento, disparidade, calibração, pontos, malha e âncoras YOLOE.
- **Frontend**: aba FW/EKF agora tem fonte (Monocular padrão / Binocular beta), movimento à direita (cm), acomodação do par (ms), seletor de disparidade (auto/nrs‑edge/SGBM); painel Mapear ganhou “Mapear em pares (passo + direita)” / “Parar pares” e mostra progresso/baseline/escala no HUD e no log.
- **Testes**: `tests/test_pair_depth.py` (baseline EKF+cmd com yaw, gates de rotação/baseline, homografia, validação ORB, disparidade→metros, calibração afim monocular pelo par) — suíte local 52 passed, 2 falhas pré‑existentes.
- **Protocolo UDP (companion/firmware)**: o GCS envia `{"cmd":"nudge_right","meters":0.12,"settle_ms":350,"step":k}` antes da captura 2 e `{"cmd":"scan_step","step_deg":...,"dwell_ms":...,"purpose":"mapping_pair"}` após processar o par; o firmware ESP32‑S3 ainda precisa implementar `nudge_right`/`scan_step` (esboço atual não implementa).

## 0.7.0 — Profundidade (ORB / binocular / image‑to‑depth ONNX) + malha densa texturizada + YOLOE 19 classes com caixa 3D

- **Fontes reais de profundidade** (`depth_sources.py`): `orb` (triangulação entre frames), `binocular` (estéreo lado a lado/empilhado com StereoSGBM; `depth = fx·b/disparidade`) e `model` (Depth‑Anything‑V2‑Small quantizado ONNX via ONNX Runtime; escala métrica calibrada pelo piso com altitude/pitch/FOV). `GET/POST /api/depth/config`, `POST /api/depth/process`, `POST /api/depth/model/download`.
- **Malha densa da grade de profundidade** (`DenseSurfaceBuilder`): triângulos só entre células vizinhas contínuas (corte de descontinuidade), textura/cor RGB da imagem por vértice, deduplicação por voxel, acumulada entre frames durante o mapeamento. `/api/map/mesh` passa a servir essa malha (`source: dense_depth`) quando existir, mantendo o height‑map do SLAM como fallback. `mesh_rev` acompanha a revisão da malha densa.
- **Casca externa (surface‑only, padrão leve)**: `prune_interior_points` remove pontos internos/duplicados (cercados pelos 6 vizinhos no voxel 0.15 m) antes de entrar na nuvem; opções `surface_only`, `surface_voxel_m`, `dense_mesh` em `/api/depth/config`.
- **YOLOE‑26n‑seg custom (19 classes)**: `carro, arvore, predio, casa, barco, bicicleta, moto, pessoa, poste, muro, morro, vaso de planta, hidrante, porta, portão, semáforo, cerca, marca de pedestre, placas` — ONNX em `models/yoloe-26n-seg.onnx` + `yoloe-26n-seg.prompts.json`. `GET /api/yoloe/status`, `POST /api/yoloe/config`, `POST /api/yoloe/anchors`.
- **bbox 2D ↔ volumetria 3D**: a máscara do YOLOE é usada para filtrar os pontos de profundidade da instância (corrigido o formato do polígono em `fix_anchors`); AABB robusto (percentis 2–98) → `Anchor` com `class_name`, `bbox_2d` e `size_m`; `/api/model3d` entrega `volumetry {size,min,max}`, rumo/distância. Fallback de piso (`ground_ray`) só quando não há profundidade suficiente.
- **Frontend**: caixas 3D wireframe + rótulo com classe/dimensões no palco Three.js, pegada 2D no Leaflet (retângulo geográfico) e popup com classe/bbox/tamanho; aba FW/EKF ganhou controles de fonte de profundidade, passo da grade, surface‑only, malha densa, YOLOE on/off + confiança e botão “Processar frame agora”. No modo binocular o YOLOE roda na metade esquerda (mesma imagem de referência dos pontos).
- **Testes**: `tests/test_dense_surface.py` (máscara, casca externa, malha da grade, corte de descontinuidade, volumetria por máscara) + validação ponta‑a‑ponta na 183 com par estéreo real (`aloeL/aloeR`): depth 7.692 pontos em 442 ms → casca 543 pts na nuvem (5.324 internos removidos) → malha 9.094 faces/2.387 vértices; YOLOE `vaso de planta` 0,437 → âncora `depth_points_volumetry` `size_m [0,606, 0,366, 0,497] m` (`mask_used=true`).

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
