# Changelog — E88 GCS Pro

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
