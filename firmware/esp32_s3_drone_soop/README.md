# ESP32-S3 Embedded Drone Firmware Reference

Papel na arquitetura:
- Coleta `BSSID` + `RSSI` em voo (nunca a Base fixa) e envia via ESP32-C3.
- Recebe mapa de referência (âncoras, Wi-Fi, rotas) e missões autônomas.
- Quando detém o *lease* de arbitragem (ou em modo autônomo), envia comandos UDP de apoio ao **E88** (`192.168.4.1:8080`), respeitando override da Base.
