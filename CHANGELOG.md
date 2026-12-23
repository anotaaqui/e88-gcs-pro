# Changelog — E88 GCS Pro

## 0.9.53 (2026-12-23) — Captura → processa → modela monocular ancorado (voo livre, 1 botão)

Reversão fácil: tag `v0.9.52-base` (= estado anterior) salva antes desta mudança.

- Novo pipeline `capture_model.py` **monocular ancorado** (sem par pseudo-estéreo): gravação livre coleta frames do slot de vídeo já com pose EKF; seleção rejeita borrados (Laplaciano), parados e duplicados por similaridade ORB; profundidade monocular por keyframe (image-to-depth + escala pelo piso automático) e **correção da nuvem ancorando pela similaridade entre frames** — matches ORB triangulados com as poses (`depth_sources._triangulate`) geram a razão de escala mediana ao longo dos raios e a translação mediana, aplicados aos pontos e à pose ancorada (cadeia multi-vista; pontos no mesmo voxel são fundidos na ingestão existente).
- Endpoints `POST /api/capture-model/start|stop`, `GET /api/capture-model/status` (stop processa em background, progresso via SSE `capture_model`); durante a gravação o ticker de profundidade ao vivo é suspenso para não duplicar a nuvem.
- UI: botões "● Gravar voo → modelar" / "■ Parar e modelar" com resumo (keyframes, ancorados, pontos, faces, âncoras, duração) na janela de mapeamento.
- Testes: `tests/test_capture_model.py` (nitidez/seleção, escala+translação da ancoragem em geometria sintética, coleta) e `tests/test_capture_model_api.py` (start→stop→relatório ponta a ponta).

## 0.9.28 (2026-12-22)

- Prioridade automatica de conexao: sem C3 -> UDP direto da base; C3 conectado + S3 ausente + rede salva -> bridge C3; C3 com S3 relay -> comandos UDP da base, telemetria via S3.
- Bridge C3 somente comandos (sem video/telemetria do drone; descarta respostas UDP); S3 relay mantem telemetria/mapa.
- UI simples mantida; Avancado recolhido guarda todas as funcoes.

## 0.9.27 (2026-12-22)

- UX simples: controle principal so com 2 sticks, LIGAR/PAREAR (POST /api/e88/ligar faz tudo), DESTRAVAR HELICE, SUBIR/LIGAR MOTOR (throttle pulse), POUSAR, EMERGENCIA, Trim frente/tras; Avancado recolhido (layout v5) com config/bridge/extras/mapeamento.
- Bridge config persistida (c3_bridge_config) e reenviada sozinha ao C3; auto-config no ticker.
- C3 USB: firmware descarta quadro grande com USB cheia (nao bloqueia); base escreve fora do lock (timeout 0.15s) sem derrubar serial; corrige travamento write timeout.
- Link nativo E88 persiste enabled entre restarts; /api/e88/ligar arma/FREE e calibra->destrava.

## 0.9.26 (2026-12-22)

- Botao "DESTRAVAR HELICE" no controle (POST /api/unlock: arma + FREE + unlock 0x40 800ms) e tecla U/mapeavel; Ligar/Parear calibrate_gyro 0x80 -> unlock 0x40.
- Link nativo E88 persiste enabled entre restarts (nao forca mais enabled=False no boot).

## 0.9.25 (2026-12-22)

- Ligar/Parear: ordem calibrate_gyro (650ms) -> unlock (800ms) no legacy9; evita a calibracao cancelar o unlock. /api/start rearma e volta para FREE mesmo se estiver em RTL/IDLE. Link direto UDP confirmado (tx/rx com drone em 192.168.1.1:7099).

## 0.9.24 (2026-12-22)

- Pareamento E88 Pro legacy9: flag unlock 0x40 (unlock motor) adicionado; Ligar/Parear manda unlock 800ms + calibrate_gyro 650ms e arma/FREE. Antes so calibrava giro e os motores ficavam travados.

## 0.9.23 (2026-12-22)

- C3 bridge reconecta sozinho no drone ao religar (config NVS; retry a cada 8s; OLED CONECTANDO/CONECTADO).
- c3_serial: timeout de escrita (C3 ocupado em Wi-Fi/scan) nao marca mais a serial como desconectada; descarta o buffer e segue; write_timeout 0.35s.

## 0.9.22 (2026-12-22)

- Trim no controle virtual E88 (botoes frente/tras/roll/yaw/reset + leitura P/R/Y/T); trim aplicado ao neutro dos frames nativos (E88NativeLink._trim), persistido no banco, GET/POST /api/trim devolvem trim e native_trim; mapeavel no teclado/gamepad.

## 0.9.21 (2026-12-22)

- Fluxo Conectar em 1 clique: selecionar rede do C3 -> Conectar -> serial COM6 automatica -> bridge_config -> aguarda CONECTADO -> liga link E88 automaticamente com transporte c3; scan automatico ao abrir config se lista vazia.

## 0.9.20 (2026-12-22)

- Bridge C3 com scan Wi-Fi: firmware wifi_scan_bridge/bridge_wifi_list; POST /api/c3/bridge/scan; seletor "Redes vistas pelo C3" na janela de configuracao com auto-selecao de rede E88; janela de configuracao visivel por padrao (layout v4) ao lado do controle.

## 0.9.19 (2026-12-22)

- OLED de status no firmware do ESP32-C3: probe I2C automatico (5/6 para placa 0.42" 72x40 com offset 28; 4/5 e outros pares para 128x64; 0x3C/0x3D); 4 linhas mostrando versao, papel (BRIDGE/S3 RELAY/TESTE), estado atual (CONECTADO/CONECTANDO/AGUARDA CFG/DESCONECT/S3 OK) e IP ou TX/RX; bridge_status reporta oled/pinos/tamanho/endereco/tx/rx. Firmware 0.9.19 gravado na COM6 e validado (OLED 5/6 72x40 0x3C).

## 0.9.18 (2026-12-22)

- Controle E88 dividido em duas janelas: "Controle E88 — Simulado" (compacta: sticks + botoes de voo + status) e "Controle E88 — Configuracao & Mapeamento" (perfil/host/transporte/bridge C3/mapeamento teclado-gamepad), com botoes no topo e no proprio controle.

## 0.9.17 (2026-12-22)

- Firmware ESP32-C3 base relay com funcao de teste de telemetria embarcada (telemetry_test enabled=true/false): sintetica 250 ms no formato do S3 e command_ack; nunca liga sozinha; desligou, volta na hora ao relay USB<->UDP. Flash pela COM6 na 183.
- Base: telemetria NDJSON do C3/S3 (ou da funcao de teste) vira TelemetryFrame e alimenta controller/EKF; POST /api/c3/serial/send; rotina tools/c3_usb_synthetic_test.py.
- Transporte no link nativo E88: "udp" (padrao, base direto no drone) ou "c3" (opcional, comandos+videos pelo USB do ESP32-C3 bridge quando o S3 estiver ausente); painel Controle E88 com seletor de transporte, Wi-Fi do drone, portas UDP comando/video, conectar bridge e teste de telemetria; endpoints /api/c3/bridge/status e /api/c3/bridge/config; firmware C3 alterna S3 relay <-> bridge E88 automaticamente.

## 0.9.16 (2026-12-22)

- Controle E88 em painel próprio "Controle E88 — Simulado" (janela do workspace aberta por padrão e em destaque), com botao "Controle E88" na barra superior: GUI do controle com LED de link, 2 joysticks grandes (throttle/yaw e pitch/roll), botoes LIGAR/PAREAR, DECOLAR, POUSAR, EMERGENCIA, Pairar, RTL, Calib., Camera, Headless, Alt. hold, Flip, Stop flight e Neutro; config do link nativo e mapeamento teclado/gamepad no banco.

## 0.9.15 (2026-12-22)

- Aba "Controle E88": 2 sticks virtuais (throttle/yaw e pitch/roll), botoes de acao do protocolo nativo, configuracao do link (perfil/host/porta/gear/deadman/allow_flight) e mapeamento de teclado e gamepad por funcao.
- Mapeamento teclado/gamepad persistido no banco (SQLite kv_store `e88_remote_bindings`; GET/POST /api/e88/remote/bindings), nao no navegador.
- Ligar/Parear (POST /api/start) simula o botao do controle com luzes piscando (arm+FREE JSON + sequencia nativa unlock/calibrate_gyro/altitude_hold conforme perfil); direcional na tela via POST /api/rc/pulse (pulso 0,6 s -> neutro) e botoes no painel de missao.
- POST /api/rc alimenta tambem o link nativo E88 quando habilitado.

## 0.9.14 (2026-12-22)

- Ciclo completo de comandos na base: /api/takeoff (exige ARM), /api/land, /api/hover, /api/rtl, /api/emergency_stop, /api/scan/stop; botoes Decolar/Pairar/Pousar/Emergencia no painel + acoes PS2; GET /api/commands com o catalogo (do arm ao pouso).
- Fix do RC: aceito armado em IDLE/FREE/HOVER (antes exigia FREE e o painel manda IDLE em "Livre").
- Protocolo nativo E88 (e88_native.py): perfis legacy9/gl21/wifi8 (uav20 experimental bloqueado), link UDP em thread com deadman/heartbeat e acoes binarias (takeoff/land/emergency/camera/cal/headless/return_home/altitude_hold/...); endpoints /api/e88/native/*; desligado por padrao e nao sobe sozinho apos restart.
- Firmware ESP32-S3 com parser JSON de todos os comandos da base, command_ack e telemetria 1 Hz via C3.
- Dados de simulacao na 183 limpos (malha, nuvem/EKF, local manual, historico, RTSP de teste, galeria/cena e logs).

## 0.9.13 (2026-12-22)

- **Slider 3D aplica alpha ao CENÁRIO 3D inteiro (canvas sobre a câmera).** O cruzamento é cenário ↔ câmera, não material do modelo: `alpha3d` agora controla `opacity` do canvas WebGL `povThree` (grid, drone, bússola, rotas, âncoras, nuvem e malha juntos), indo até 0 para deixar só a imagem da câmera. O slider Cam (`alphaCam`) segue no `povDroneCam`. Removido o alpha por material introduzido na 0.9.12 (não mexia no resto da cena e ainda transformava 0 em 0,88 pelo `|| 0.88`).

## 0.9.12 (2026-12-22)

- **Slider 3D do modelo agora vai até alpha 0 (nuvem + malha densa).** O handler `alpha3d` aplica `opacity`/`transparent` em `cloudPointsObj.material` e `meshSurfaceObj.material` na hora (antes só o slider da câmera `alphaCam` tinha handler; o 3D só era lido na criação da nuvem e a malha nem recebia opacidade). Removido o fallback `|| 0.88`, que convertia o zero no valor padrão: agora só usa 0,88 quando o valor não é numérico (NaN) e satura em 0..1. `depthWrite` acompanha (ligado em alpha ≥ 1, desligado em translúcido) e o alpha atual é aplicado logo após criar nuvem/malha.

## 0.9.11 (2026-12-22)

- **Follow: lock imediato + snap YOLOE assíncrono (corrige o 500 no clique).** O `/api/follow/lock` volta a 200 em ~70 ms: trava na hora pelo ponto (caixa 150×110) no frame atual e o YOLOE roda em worker assíncrono (`_follow_yolo_worker`), refinando classe/tamanho e recentralizando pelo offset detecção-centro do lock (por geração de trava; snap de trava antiga é descartado). Antes o endpoint esperava o YOLOE (~0,7 s; ~8 s no 1º uso) e ainda quebrava com `ValueError` ao fazer `array or frame` (truth value de numpy).
- **Re-detecção periódica fora do ticker:** o YOLOE não bloqueia mais o loop LK/Kalman; o ticker só roda o tracker rápido e o worker aplica o resíduo (detecção − centro de referência do frame capturado) quando o modelo termina. O tracker continua seguindo durante a inferência (antes cada detecção congelava o loop e jogava em COAST).
- **LK em JPEG:** limite do erro fotométrico do LK subiu de 3,0 para 12,0 — em JPEG q≤78 o erro fica ~4–9 mesmo com movimento correto (o limite antigo rejeitava 94–99% dos pontos e o follow caía em COAST no primeiro frame). Medido no simulador UDP (alvo 190×110 a 2,2 px/frame, 12,5 fps): lock 71–122 ms, snap `predio` em ~0,6 s, 97% dos quadros em TRACKING, erro médio 1,7 px (máx 6,2 px), atração coast durante o oclusor e retomada.

## 0.9.10 (2026-12-22)

- Remove o pacote experimental "melhorias" e o toggle do follow (checkbox, POST /api/follow/config, LK em grade/inliers guiados, Kalman com aceleração, template no coast): como o modo clássico venceu no bench de oclusão (0.9.9), o tracker fica único — cantos + mediana + Kalman CV + re-detecção YOLOE. Ficam as guardas anti-perda da 0.9.9 (IoU>=0,20 no lock por ponto, caixa de ponto 150x110).

## 0.9.9 (2026-12-22)

- Follow anti-perda + opção de melhorias: checkbox "Melhorias" + POST /api/follow/config ligam/desligam o pacote experimental (LK em grade + inliers guiados pela velocidade, Kalman com aceleração, R adaptativo, reaquisição por template matchTemplate no coast). Medição no bench de oclusão (299 frames, carro em placa com oclusor largo, sem YOLO p/ isolar): clássico erro médio 22,2 px / IoU>0,3 em 100% / erro em oclusão 30,3 px contra 94,2 px / 51,2% / 164,6 px das melhorias (grade inclui fundo e CA estoura no coast) — padrão = clássico (melhorias desligadas), re-detecção YOLOE sempre ligada. Guardas novas nos dois modos: lock por ponto aceita re-detecção YOLOE só com IoU>=0,20 vs caixa prevista (detecção vizinha não sequestra mais a trava) e caixa de ponto menor (150x110).

## 0.9.8 (2026-12-22)

- Follow com a base ligada: botão "Travar alvo" + clique na câmera trava o objeto (snap YOLOE na classe sob o clique, ou caixa por ponto); acompanhamento por fluxo óptico Lucas-Kanade (mediana + escala) fundido em Kalman 2D de imagem, com coast na oclusão (sem re-semeear no fundo) e re-detecção YOLOE com gate que alarga no coast. Caixa colorida por estado (TRACKING/COAST/LOST) sobre a imagem. Checkbox "Controlar" liga o RC da base (yaw centraliza, pitch mantém o tamanho aparente do lock; throttle/roll zerados); prioridade manual: qualquer eixo manual do operador desliga o controle do follow na hora. Endpoints: POST /api/follow/lock, POST /api/follow/release, GET /api/follow/status, POST /api/follow/control, GET /api/follow/package (assinatura do alvo p/ debug). Follow autônomo no ESP32-S3 descartado a pedido: sem técnica embarcada robusta o suficiente p/ alvo em movimento, fica só o follow com a base ligada.

## 0.9.7 (2026-12-22)

- YOLOE com 41 classes: + fogão, móvel, armário, pia, garrafa, geladeira, tomada, bancada, lustre, lâmpada, sofá, laptop (modelo/prompts em models/, fora do git; backup das 29 em yoloe-29classes_backup.*). Classes adicionadas a pedido, sem teste dedicado de detection.

## 0.9.6 (2026-12-22)

- Modo Orbit/Top-Down mostra a posicao atual da camera-drone em relacao ao modelo: pose do EKF (east/north/alt + yaw/pitch/roll) com eixos do corpo (AxesHelper), rotulo DRONE e linha ate o centro do modelo (alvo do Orbit); oculto no POV (onde a camera e o proprio drone). Em voo com telemetria o drone e sempre mostrado mesmo sem cena mapeada (barometro/giroscopio/bussola/fluxo via EKF): sem malha carregada o Orbit segue a pose (camera+alvo transladam juntos) e o Top-Down centra no drone. Bussola 3D que segue o drone em todos os eixos (anel cardinal N/E/S/W + agulha do rumo na altitude do drone) e mostrador de eixos no canto do painel 3D (tripe X/Y/Z projetado + vista TOPO/BAIXO/LADO/FRENTE), sem horizonte artificial no painel 3D.

## 0.9.5 (2026-12-22)

- Corrige as faces invisiveis na tela: o frontend usava indices literais [0,1,2] para cada face em vez dos indices reais [q[0],q[1],q[2]] — toda a malha era desenhada repetindo os 3 primeiros vertices (patch de ~3 cm). Desligar a nuvem nao deixava nada porque a "malha" era esse patch minusculo.

## 0.9.4 (2026-12-22)

- Faces visiveis na tela: malha com MeshBasicMaterial (cor flat por vertice, sem depender de normais/luz), frustumCulled=false, renderOrder 2, e enquadramento da camera mais próximo da malha ao carregar.

## 0.9.3 (2026-12-22)

- Corrige faces invisiveis na tela: deduplicacao do DenseSurfaceBuilder com voxel 0,06 m fundia vertices vizinhos da grade densa (passo 4 px ~0,03 m a 3 m) gerando triangulos degenerados (area zero, nada rasterizado — so os cloud points apareciam; desligar nuvem nao deixava nada). Voxel de deduplicacao 0,01 m, triangulos degenerados pulados, estado persistido v2 (arquivos v1 sao ignorados no restore e a malha e reconstruida no proximo mapeamento).

## 0.9.2 (2026-12-22)

- Faces visiveis na tela: ao carregar a malha pela primeira vez, a camera e enquadrada nos limites da malha (centro + extensao) — antes a cena ficava minuscula na camera padrao e so os cloud points apareciam. Opacidade da malha 0,95.

## 0.9.1 (2026-12-22)

- Corrige as faces na tela: o toggle Faces/Nuvem e o POV+Modelo agora buscam a malha (`refreshMapData`) ao ligar; faces ligadas por padrao ao abrir o app (botao verde + fetch automatico); opacidade da malha 0,85.
- Persiste a malha densa (`data/dense_mesh.json.gz`, gzip) e restaura no startup — faces sobrevivem ao restart sem remapear; scene load limpa e persiste vazio.
- Persiste nuvem/EKF/mapper tambem sem telemetria: ticker chama `_maybe_persist_dynamic()` e `_run_depth_yolo`/`_run_pair_yolo` persistem apos cada frame/par.
- Corrige a causa raiz da nuvem perdida: `SensorFusionEKF.state_dict/restore_state` implementados (nao existiam — `dynamic_state_dict()` lancava AttributeError e a persistencia falhava em silencio); `restore_dynamic_state` reforçado por secao (EKF/SLAM/celulas isolados).
- Testes: roundtrip EKF + nuvem, persistencia da malha em arquivo, toggle Faces busca a malha. Suite 59 passed (2 falhas pre-existentes).

## 0.9.0 (2026-12-22)

- Grade densa: sample_step_px padrao 4, max_depth_m 50, DenseSurfaceBuilder voxel 0,06 e aresta binocular 1,0 m.
- FOV configuravel na UI (FW/EKF) + profundidade maxima, persistidos em /api/depth/config.
- YOLOE detecta em tiles de 512 px para imagens panoramicas (proporcao > 1,6) com NMS.
- YOLOE 29 classes: + meio-fio, parede, linha dupla de pista, linha simples de pista, janela, lixeira, banco de praca, mesa, telhado, rua (porta/muro ja existiam). Modelo em models/yoloe-26n-seg.onnx (fora do git).
- Volumetria por cluster de profundidade (mediana +- max(1,2 m, 35%)) + AABB percentis 5-95 em fix_anchors.
- ESP32-S3: GET /api/esp32/bbox-refs e POST /api/esp32/send-bbox-refs enviam apenas vetores de bbox [minE,minN,minU,maxE,maxN,maxU]; sync-map inclui bbox_refs; firmware guarda ate 64 vetores (pollBboxRefsUdp, sem lib nova).
- Baseline do par calculada por estimate_baseline e usada em todas as inferencias (binocular, monocular escalado, nuvem/malha, volumetria).
- Testes: tests/test_v09_improvements.py; suite local 55 passed (2 falhas pre-existentes). Baseline de reversao: tag v0.8.1-base (0c740f2).

## 0.8.1 (2026-12-22)

- Correção da malha densa no par pseudo-estéreo: pontos do par levam `gu/gv` (grade do matcher 640×480) além de `u/v` (imagem original, máscara YOLOE); `DenseSurfaceBuilder` usa `gu/gv`. Antes, imagens fora de 640×480 (ex.: Flickr1024 retrato) geravam 0 faces.
- Validação outdoor sem baseline/EKF: 13 pares (Flickr1024 e Holopix50k): Flickr1024 7/7 passam no gate ORB (dx 2–122 px, dy ≤2,9 px), nrs-edge 95–100% válido (~1 s) vs SGBM 29–64% (~0,2 s), malha 471–2.279 faces; Holopix50k tem paralaxe ~0–5 px/reversa e é rejeitado pelo gate.

## 0.8.0 (2026-12-22)

- Captura por passo em par (pseudo-estéreo): captura 1 → desloca direita (12 cm padrão) → captura 2 → disparidade/baseline → gira passo; sessão event-driven (`/api/mapping/pairs/start|stop|status`, SSE `pair_step`), sem polling de 0,4 s durante os pares.
- Baseline estimada pelo EKF/Kalman (acc/giro + fluxo óptico + barômetro + bússola) fundida com o comando, com σ e gates (rotação, baseline mínima, validação ORB de paralaxe horizontal); compensação de rotação por homografia.
- Monocular (padrão) com escala métrica ancorada pelo par via ajuste afim robusto em inverse-depth (substitui o piso); binocular (beta) usa o par como estéreo sem baseline declarada.
- Disparidade do par via nrs-edge ONNX 24,4 MB (auto/nrs_edge) com fallback SGBM; `POST /api/depth/process_pair` para bench/teste.
- Frontend: controles de par (cm, acomodação, matcher), botões “Mapear em pares (passo + direita)” / “Parar pares”, HUD com progresso/baseline/escala.
- Testes: `tests/test_pair_depth.py` (7 testes); suíte local 52 passed (2 falhas pré-existentes).

## 0.7.0 (2026-12-22)

- Profundidade real: ORB, binocular (StereoSGBM) e image-to-depth ONNX (Depth-Anything-V2-Small quantizado); endpoints `/api/depth/config|process|model/download`.
- Malha densa triangulada da grade de profundidade (`DenseSurfaceBuilder`) com textura RGB por vértice, corte de descontinuidade e acúmulo entre frames; `/api/map/mesh` prioriza essa malha (`dense_depth`).
- Surface-only padrão leve: `prune_interior_points` (voxel 0,15 m) remove pontos internos/duplicados da nuvem; configurável.
- YOLOE-26n-seg ONNX custom com 19 classes (carro, arvore, predio, casa, barco, bicicleta, moto, pessoa, poste, muro, morro, vaso de planta, hidrante, porta, portão, semáforo, cerca, marca de pedestre, placas) + prompts json.
- bbox 2D ↔ volumetria 3D: máscara do YOLOE filtra pontos de profundidade (correção do formato do polígono em `fix_anchors`), AABB robusto 2–98%, `class_name/bbox_2d/size_m/volumetria` em `/api/model3d`.
- Frontend: caixas 3D + rótulo no Three.js, pegada 2D no Leaflet, controles de profundidade/YOLOE na aba FW/EKF, botão “Processar frame agora”.
- Binocular: YOLOE roda na imagem de referência (metade esquerda) alinhada às coordenadas (u,v) dos pontos.
- Testes: `tests/test_dense_surface.py`; suíte local 45 passed (2 falhas pré-existentes: `test_ekf_yaw_wrap_and_gate`, `test_topology_arbitration_and_relay`).

## 0.6.1

- Reconhecimento de localidade com ONNX Runtime (MobileNetV3-Small 1024-d, TTA flip, cosseno centralizado), endpoints `/api/place/*`.

## 0.6.0

- Navegação = Kalman de sensores + Wi-Fi/CNN opcionais; SLAM visual/fluxo óptico só para mapear/referenciar/georreferenciar; mapear/reconhecer/hold; SSE; POV + modelo rastreado.
