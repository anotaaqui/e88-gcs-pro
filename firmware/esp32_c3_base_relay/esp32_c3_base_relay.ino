#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <Preferences.h>
#include <Wire.h>
#include <math.h>

// ESP32-C3 Base Bridge / Relay (USB-CDC NDJSON)
//
// Papeis automaticos:
//   1) S3 presente  -> conecta no AP "E88-S3-SYNC" do ESP32-S3 e faz relay USB <-> UDP 4210.
//   2) S3 ausente   -> assume o papel de BRIDGE do drone: conecta no AP Wi-Fi do E88
//      (ssid/senha/host/porta configurados pela base via {"type":"bridge_config",...}),
//      envia datagramas da base ao drone ({"type":"udp_tx","hex":"..."}) e devolve os
//      datagramas do drone a base ({"type":"udp_rx","hex":"...","len":N}).
//   3) Funcao de teste embarcada (nunca liga sozinha): {"cmd":"telemetry_test","enabled":true}
//      emite telemetria sintetica NDJSON a cada 250 ms; enabled:false retorna NA HORA ao papel atual.
static const char* S3_AP_SSID = "E88-S3-SYNC";
static const char* S3_AP_PASS = "12345678";
static const IPAddress S3_IP(192, 168, 10, 1);
static const uint16_t S3_UDP_PORT = 4210;

enum BridgeMode { MODE_INIT = 0, MODE_S3_RELAY = 1, MODE_E88_BRIDGE = 2 };
BridgeMode mode = MODE_INIT;

WiFiUDP udp;
WiFiUDP videoUdp;
uint16_t bridgeVideoPort = 8888;
Preferences prefs;
String serialBuf;
String bridgeSsid = "";
String bridgePass = "";
String bridgeHost = "192.168.1.1";
uint16_t bridgePort = 7099;
unsigned long bootMs = 0;
unsigned long lastReconnectMs = 0;
unsigned long lastStatusMs = 0;
bool bridgeUpReported = false;
int lastModeReported = -1;

// Teste de telemetria (funcao embarcada, so roda quando pedido)
bool simMode = false;
unsigned long lastSimMs = 0;
unsigned long simStartMs = 0;
uint32_t simSeq = 0;
unsigned long txCount = 0;
unsigned long rxCount = 0;

static bool wifiUp() { return WiFi.status() == WL_CONNECTED; }

// ---------- OLED SSD1306 128x64 I2C (GPIO4 SDA / GPIO5 SCL / 0x3C) ----------
static const int PIN_OLED_SDA = 4;
static const int PIN_OLED_SCL = 5;
static bool oledReady = false;
static uint8_t oledAddr = 0x3C;
static int oledSda = -1, oledScl = -1;
static uint8_t oledW = 128, oledH = 64, oledPages = 8, oledColOffset = 0;
static bool oledSmall = false;
static uint8_t oledFb[128 * 64 / 8];
static unsigned long lastOledMs = 0;
static const char* lastBridgeState = "init";

static const uint8_t OLED_FONT[36][5] = {
  {0x3E,0x51,0x49,0x45,0x3E},{0x00,0x42,0x7F,0x40,0x00},{0x42,0x61,0x51,0x49,0x46},{0x21,0x41,0x45,0x4B,0x31},
  {0x18,0x14,0x12,0x7F,0x10},{0x27,0x45,0x45,0x45,0x39},{0x3C,0x4A,0x49,0x49,0x30},{0x01,0x71,0x09,0x05,0x03},
  {0x36,0x49,0x49,0x49,0x36},{0x06,0x49,0x49,0x29,0x1E},
  {0x7E,0x11,0x11,0x11,0x7E},{0x7F,0x49,0x49,0x49,0x36},{0x3E,0x41,0x41,0x41,0x22},{0x7F,0x41,0x41,0x22,0x1C},
  {0x7F,0x49,0x49,0x49,0x41},{0x7F,0x09,0x09,0x09,0x01},{0x3E,0x41,0x49,0x49,0x7A},{0x7F,0x08,0x08,0x08,0x7F},
  {0x00,0x41,0x7F,0x41,0x00},{0x20,0x40,0x41,0x3F,0x01},{0x7F,0x08,0x14,0x22,0x41},{0x7F,0x40,0x40,0x40,0x40},
  {0x7F,0x02,0x0C,0x02,0x7F},{0x7F,0x04,0x08,0x10,0x7F},{0x3E,0x41,0x41,0x41,0x3E},{0x7F,0x09,0x09,0x09,0x06},
  {0x3E,0x41,0x51,0x21,0x5E},{0x7F,0x09,0x19,0x29,0x46},{0x46,0x49,0x49,0x49,0x31},{0x01,0x01,0x7F,0x01,0x01},
  {0x3F,0x40,0x40,0x40,0x3F},{0x1F,0x20,0x40,0x20,0x1F},{0x3F,0x40,0x38,0x40,0x3F},{0x63,0x14,0x08,0x14,0x63},
  {0x07,0x08,0x70,0x08,0x07},{0x61,0x51,0x49,0x45,0x43}
};

static void oledCmd(uint8_t c) {
  Wire.beginTransmission(oledAddr);
  Wire.write(0x00);
  Wire.write(c);
  Wire.endTransmission();
}

static void oledFlush() {
  for (int page = 0; page < (int)oledPages; page++) {
    oledCmd((uint8_t)(0xB0 | page));
    oledCmd((uint8_t)(0x00 | (oledColOffset & 0x0F)));
    oledCmd((uint8_t)(0x10 | ((oledColOffset >> 4) & 0x0F)));
    for (int off = 0; off < (int)oledW; off += 16) {
      int n = (int)oledW - off; if (n > 16) n = 16;
      Wire.beginTransmission(oledAddr);
      Wire.write(0x40);
      Wire.write(&oledFb[page * 128 + off], n);
      Wire.endTransmission();
    }
  }
}

static void oledText(int x, int y, const char* text) {
  if (!text) return;
  for (size_t k = 0; text[k] && x < (int)oledW - 5; k++, x += 6) {
    char ch = text[k];
    if (ch >= 'a' && ch <= 'z') ch = (char)(ch - 32);
    uint8_t cols[5] = {0, 0, 0, 0, 0};
    if (ch >= '0' && ch <= '9') memcpy(cols, OLED_FONT[ch - '0'], 5);
    else if (ch >= 'A' && ch <= 'Z') memcpy(cols, OLED_FONT[10 + ch - 'A'], 5);
    else if (ch == ':') cols[1] = 0x36;
    else if (ch == '.') cols[2] = 0x60;
    else if (ch == '-') { cols[1] = 0x08; cols[2] = 0x08; cols[3] = 0x08; }
    else if (ch == '/') { cols[0] = 0x60; cols[1] = 0x18; cols[2] = 0x06; }
    else if (ch == '%') { cols[0] = 0x63; cols[1] = 0x13; cols[2] = 0x08; cols[3] = 0x64; cols[4] = 0x63; }
    else if (ch == '_') cols[0] = cols[1] = cols[2] = cols[3] = cols[4] = 0x40;
    for (int cx = 0; cx < 5; cx++) for (int cy = 0; cy < 7; cy++) {
      if (cols[cx] & (1 << cy)) {
        int px = x + cx, py = y + cy;
        if (px >= 0 && px < (int)oledW && py >= 0 && py < (int)oledH) oledFb[px + (py / 8) * 128] |= (uint8_t)(1 << (py % 8));
      }
    }
  }
}

static void oledInit() {
  // Procura OLED em pares I2C comuns no ESP32-C3: 5/6 (placa 0.42" onboard),
  // depois 4/5 (default do bridge), 8/9 (SuperMini), etc.
  static const int pairs[7][2] = {{5, 6}, {4, 5}, {8, 9}, {6, 7}, {1, 2}, {20, 21}, {3, 4}};
  static const uint8_t addrs[2] = {0x3C, 0x3D};
  bool found = false;
  for (int pi = 0; pi < 7 && !found; pi++) {
    int sda = pairs[pi][0], scl = pairs[pi][1];
    Wire.begin(sda, scl);
    Wire.setClock(100000);
    delay(5);
    for (int ai = 0; ai < 2 && !found; ai++) {
      Wire.beginTransmission(addrs[ai]);
      if (Wire.endTransmission() == 0) {
        oledSda = sda; oledScl = scl; oledAddr = addrs[ai]; found = true;
      }
    }
  }
  if (!found) { oledReady = false; return; }
  // 72x40 (0.42"): SDA=5/SCL=6; 128x64: demais pares.
  oledSmall = (oledSda == 5 && oledScl == 6);
  if (oledSmall) { oledW = 72; oledH = 40; oledPages = 5; oledColOffset = 28; }
  else { oledW = 128; oledH = 64; oledPages = 8; oledColOffset = 0; }
  uint8_t mux = (uint8_t)(oledH - 1);
  uint8_t initSeq[] = {0xAE,0xD5,0x80,0xA8,mux,0xD3,0x00,0x40,0x8D,0x14,0x20,0x00,
                       0xA1,0xC8,0xDA,0x12,0x81,0x7F,0xD9,0xF1,0xDB,0x40,0xA4,0xA6,0xAF};
  for (size_t i = 0; i < sizeof(initSeq); i++) oledCmd(initSeq[i]);
  memset(oledFb, 0, sizeof(oledFb));
  oledFlush();
  oledReady = true;
}

static const char* roleLabel() {
  if (simMode) return "TELEMETRIA TEST";
  if (mode == MODE_S3_RELAY) return "S3 RELAY";
  if (mode == MODE_E88_BRIDGE) return "BRIDGE E88";
  return "INICIANDO";
}

static const char* stateLabel() {
  if (simMode) return "TESTE 250MS";
  if (strcmp(lastBridgeState, "connected") == 0) return "CONECTADO";
  if (strcmp(lastBridgeState, "connecting") == 0) return "CONECTANDO";
  if (strcmp(lastBridgeState, "waiting_bridge_config") == 0) return "AGUARDANDO CFG";
  if (strcmp(lastBridgeState, "disconnected") == 0) return "DESCONECTADO";
  if (strcmp(lastBridgeState, "s3_connected") == 0) return "S3 CONECTADO";
  return "INICIANDO";
}

static void oledShowStatus() {
  if (!oledReady) return;
  char l1[24], l2[24], l3[24], l4[24];
  bool showIp = wifiUp() && ((millis() / 2500) % 2 == 0);
  memset(oledFb, 0, sizeof(oledFb));
  if (oledSmall) {
    // 72x40 (12 chars x 4 linhas compactas): papel + estado + IP/contadores
    snprintf(l1, sizeof(l1), "C3 0.9.19");
    const char* r;
    if (simMode) r = "TESTE";
    else if (mode == MODE_S3_RELAY) r = "S3 RELAY";
    else if (mode == MODE_E88_BRIDGE) r = "BRIDGE";
    else r = "INIT";
    snprintf(l2, sizeof(l2), "%s", r);
    const char* s;
    if (simMode) s = "250MS";
    else if (strcmp(lastBridgeState, "connected") == 0) s = "CONECTADO";
    else if (strcmp(lastBridgeState, "connecting") == 0) s = "CONECTANDO";
    else if (strcmp(lastBridgeState, "waiting_bridge_config") == 0) s = "AGUARDA CFG";
    else if (strcmp(lastBridgeState, "disconnected") == 0) s = "DESCONECT";
    else if (strcmp(lastBridgeState, "s3_connected") == 0) s = "S3 OK";
    else s = "INIT";
    snprintf(l3, sizeof(l3), "%s", s);
    if (showIp) snprintf(l4, sizeof(l4), "%s", WiFi.localIP().toString().c_str());
    else snprintf(l4, sizeof(l4), "T%lu R%lu", txCount, rxCount);
    oledText(0, 0, l1); oledText(0, 10, l2); oledText(0, 20, l3); oledText(0, 30, l4);
  } else {
    snprintf(l1, sizeof(l1), "E88-C3 0.9.19");
    snprintf(l2, sizeof(l2), "%s", roleLabel());
    snprintf(l3, sizeof(l3), "%s", stateLabel());
    if (showIp) snprintf(l4, sizeof(l4), "IP %s", WiFi.localIP().toString().c_str());
    else snprintf(l4, sizeof(l4), "TX %lu RX %lu", txCount, rxCount);
    oledText(0, 0, l1); oledText(0, 16, l2); oledText(0, 32, l3); oledText(0, 48, l4);
  }
  oledFlush();
}

// ---------- mini parser JSON ----------
static bool jsonStr(const String& line, const char* key, String* out) {
  String pat = String("\"") + key + "\"";
  int i = line.indexOf(pat);
  if (i < 0) return false;
  int c = line.indexOf(':', i + pat.length());
  if (c < 0) return false;
  int q1 = line.indexOf('"', c + 1);
  if (q1 < 0) return false;
  int q2 = line.indexOf('"', q1 + 1);
  if (q2 < 0) return false;
  *out = line.substring(q1 + 1, q2);
  return true;
}

static bool jsonBool(const String& line, const char* key, bool dflt) {
  String pat = String("\"") + key + "\"";
  int i = line.indexOf(pat);
  if (i < 0) return dflt;
  int c = line.indexOf(':', i + pat.length());
  if (c < 0) return dflt;
  String rest = line.substring(c + 1);
  rest.trim();
  if (rest.startsWith("true")) return true;
  if (rest.startsWith("false")) return false;
  return dflt;
}

static void oledShowStatus();

static void emitStatus(const char* state) {
  lastBridgeState = state;
  char out[560];
  String ip = wifiUp() ? WiFi.localIP().toString() : String("-");
  snprintf(out, sizeof(out),
    "{\"type\":\"bridge_status\",\"payload\":{\"mode\":\"%s\",\"state\":\"%s\",\"wifi\":%s,\"ip\":\"%s\","
    "\"ssid\":\"%s\",\"host\":\"%s\",\"port\":%u,\"s3_ap\":\"%s\",\"sim\":%s,\"oled\":%s,"
    "\"oled_pins\":\"%d/%d\",\"oled_size\":\"%ux%u\",\"oled_addr\":\"0x%02X\",\"tx\":%lu,\"rx\":%lu}}",
    mode == MODE_S3_RELAY ? "s3_relay" : (mode == MODE_E88_BRIDGE ? "e88_bridge" : "init"),
    state, wifiUp() ? "true" : "false", ip.c_str(), bridgeSsid.c_str(),
    bridgeHost.c_str(), (unsigned)bridgePort, S3_AP_SSID, simMode ? "true" : "false",
    oledReady ? "true" : "false", oledSda, oledScl, (unsigned)oledW, (unsigned)oledH, (unsigned)oledAddr,
    txCount, rxCount);
  Serial.println(out);
  oledShowStatus();
}

// ---------- funcao de teste de telemetria (embarcada) ----------
static void telemetryTestStep() {
  float t = (millis() - simStartMs) / 1000.0f;
  float yaw = fmodf(t * 12.0f, 360.0f);
  float alt = 1.5f + 0.8f * sinf(t * 0.8f);
  float roll = 4.0f * sinf(t * 1.3f);
  float pitch = 3.0f * cosf(t * 1.1f);
  bool armed = (t > 4.0f);
  const char* modeName = armed ? "HOVER" : "IDLE";
  char line[640];
  snprintf(line, sizeof(line),
    "{\"type\":\"telemetry\",\"payload\":{\"timestamp_ms\":%lu,\"dt_s\":0.25,"
    "\"armed\":%s,\"mode\":\"%s\",\"fw_version\":\"bench-c3-0.9.19\",\"chip\":\"ESP32-C3\","
    "\"imu\":{\"roll_deg\":%.2f,\"pitch_deg\":%.2f,\"yaw_deg\":%.2f,"
    "\"gx_rad_s\":%.3f,\"gy_rad_s\":%.3f,\"gz_rad_s\":%.3f,\"alt_m\":%.2f},"
    "\"flow\":{\"vx_m_s\":%.2f,\"vy_m_s\":%.2f,\"quality\":0.80},"
    "\"gps\":null,\"ranges\":[],\"lidar2d\":[],"
    "\"bench\":\"synthetic_usb\",\"seq\":%lu}}",
    (unsigned long)millis(), armed ? "true" : "false", modeName,
    roll, pitch, yaw, 0.01f * sinf(t), 0.01f * cosf(t), 0.05f, alt,
    0.20f * cosf(t), 0.10f * sinf(t), (unsigned long)simSeq++);
  Serial.println(line);
}

static void handleCommandInSim(const String& line) {
  String cmd = "desconhecido";
  jsonStr(line, "cmd", &cmd);
  char out[256];
  snprintf(out, sizeof(out),
    "{\"type\":\"command_ack\",\"payload\":{\"cmd\":\"%s\",\"ok\":true,\"reason\":\"bench_sim\",\"source\":\"esp32_c3_base\"}}",
    cmd.c_str());
  Serial.println(out);
}

static bool telemetryTestToggle(const String& line) {
  if (line.indexOf("\"telemetry_test\"") < 0 && line.indexOf("bench_sim") < 0) return false;
  if (line.indexOf("\"enabled\"") < 0) return false;
  bool en = jsonBool(line, "enabled", false);
  simMode = en;
  simSeq = 0;
  simStartMs = millis();
  lastSimMs = 0;
  char ack[192];
  snprintf(ack, sizeof(ack),
    "{\"type\":\"bench\",\"payload\":{\"fn\":\"telemetry_test\",\"mode\":\"synthetic_usb\",\"enabled\":%s,\"interval_ms\":250}}",
    en ? "true" : "false");
  Serial.println(ack);
  if (en) {
    emitStatus("telemetry_test");
  } else {
    const char* st = "init";
    if (mode == MODE_S3_RELAY) st = wifiUp() ? "s3_connected" : "connecting";
    else if (mode == MODE_E88_BRIDGE) {
      if (wifiUp()) st = "connected";
      else st = bridgeSsid.length() ? "connecting" : "waiting_bridge_config";
    }
    emitStatus(st);
  }
  return true;
}

// ---------- scan Wi-Fi pelo C3 (acha o AP do drone para o bridge) ----------
static void sendBridgeWifiScan() {
  // Reset do radio: em "connecting" o scan do core ESP32 retorna -2 (WIFI_SCAN_FAILED).
  WiFi.disconnect(true, false);
  delay(80);
  WiFi.mode(WIFI_OFF);
  delay(120);
  WiFi.mode(WIFI_STA);
  delay(150);
  int raw = WiFi.scanNetworks(false, true);
  int n = raw < 0 ? 0 : raw;
  String out;
  out.reserve(256 + n * 80);
  out = "{\"type\":\"bridge_wifi_list\",\"payload\":{\"count\":";
  out += raw;
  out += ",\"networks\":[";
  int shown = 0;
  for (int i = 0; i < n && shown < 24; i++) {
    String ssid = WiFi.SSID(i);
    if (ssid.length() == 0) continue;
    ssid.replace("\"", "'");
    if (shown > 0) out += ",";
    out += "{\"ssid\":\"";
    out += ssid;
    out += "\",\"rssi\":";
    out += WiFi.RSSI(i);
    out += ",\"auth\":";
    out += (int)WiFi.encryptionType(i);
    out += ",\"ch\":";
    out += WiFi.channel(i);
    out += "}";
    shown++;
  }
  out += "]}}";
  Serial.println(out);
  WiFi.scanDelete();
  // Retoma a funcao normal apos o scan (AP do S3 ou AP do drone se ja configurado).
  if (mode == MODE_E88_BRIDGE && bridgeSsid.length() > 0) startE88Wifi();
  else { WiFi.begin(S3_AP_SSID, S3_AP_PASS); }
  oledShowStatus();
}

// ---------- bridge E88 (UDP binario/JSON pelos dois lados via USB) ----------
static void startE88Wifi() {
  if (bridgeSsid.length() == 0) return;
  WiFi.disconnect();
  delay(30);
  if (bridgePass.length() > 0) WiFi.begin(bridgeSsid.c_str(), bridgePass.c_str());
  else WiFi.begin(bridgeSsid.c_str());
  lastReconnectMs = millis();
  lastStatusMs = millis();
}

static void handleBridgeConfig(const String& line) {
  String v;
  if (jsonStr(line, "ssid", &v)) bridgeSsid = v;
  if (jsonStr(line, "pass", &v)) bridgePass = v;
  if (jsonStr(line, "host", &v)) bridgeHost = v;
  if (line.indexOf("\"port\"") >= 0) {
    int i = line.indexOf("\"port\"");
    int c = line.indexOf(':', i + 6);
    if (c >= 0) {
      int p = line.substring(c + 1).toInt();
      if (p > 0 && p < 65536) bridgePort = (uint16_t)p;
    }
  }
  if (line.indexOf("\"video_port\"") >= 0) {
    int i = line.indexOf("\"video_port\"");
    int c = line.indexOf(':', i + 12);
    if (c >= 0) {
      int vp = line.substring(c + 1).toInt();
      if (vp > 0 && vp < 65536) bridgeVideoPort = (uint16_t)vp;
    }
  }
  prefs.putString("ssid", bridgeSsid);
  prefs.putString("pass", bridgePass);
  prefs.putString("host", bridgeHost);
  prefs.putUShort("port", bridgePort);
  prefs.putUShort("vport", bridgeVideoPort);
  mode = MODE_E88_BRIDGE;
  bridgeUpReported = false;
  startE88Wifi();
  emitStatus("connecting");
}

static int hexVal(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

static void sendHexUdp(const String& line) {
  String hex;
  if (!jsonStr(line, "hex", &hex)) return;
  uint8_t buf[256];
  size_t n = 0;
  for (size_t i = 0; i + 1 < hex.length() && n < sizeof(buf); i += 2) {
    int h = hexVal(hex[i]), l = hexVal(hex[i + 1]);
    if (h < 0 || l < 0) continue;
    buf[n++] = (uint8_t)((h << 4) | l);
  }
  if (n == 0 || !wifiUp()) return;
  udp.beginPacket(bridgeHost.c_str(), bridgePort);
  udp.write(buf, n);
  udp.endPacket();
  txCount++;
}

static void forwardBridgeUdp() {
  int pktSize = udp.parsePacket();
  if (pktSize <= 0) return;
  uint8_t buf[256];
  int n = udp.read(buf, sizeof(buf));
  if (n <= 0) return;
  static const char* HEXDIG = "0123456789abcdef";
  String out;
  out.reserve(n * 2 + 96);
  out = "{\"type\":\"udp_rx\",\"payload\":{\"len\":";
  out += n;
  out += ",\"from\":\"";
  out += udp.remoteIP().toString();
  out += ":";
  out += udp.remotePort();
  out += "\",\"hex\":\"";
  for (int i = 0; i < n; i++) {
    out += HEXDIG[(buf[i] >> 4) & 0xF];
    out += HEXDIG[buf[i] & 0xF];
  }
  out += "\"}}";
  // Nunca bloquear a USB: se o PC nao esta drenando (ou e video grande), descarta o quadro.
  if (Serial.availableForWrite() > (int)out.length() + 2) { Serial.println(out); rxCount++; }
}

// ---------- video do drone pelo bridge (UDP video_port -> USB video_rx) ----------
static void forwardBridgeVideo() {
  int pktSize = videoUdp.parsePacket();
  if (pktSize <= 0) return;
  static uint8_t vbuf[8192];
  int n = videoUdp.read(vbuf, sizeof(vbuf));
  if (n <= 0) return;
  static const char* HEXDIG = "0123456789abcdef";
  String out;
  out.reserve(n * 2 + 110);
  out = "{\"type\":\"video_rx\",\"payload\":{\"len\":";
  out += n;
  out += ",\"from\":\"";
  out += videoUdp.remoteIP().toString();
  out += ":";
  out += videoUdp.remotePort();
  out += "\",\"hex\":\"";
  for (int i = 0; i < n; i++) {
    out += HEXDIG[(vbuf[i] >> 4) & 0xF];
    out += HEXDIG[vbuf[i] & 0xF];
  }
  out += "\"}}";
  if (Serial.availableForWrite() > (int)out.length() + 2) { Serial.println(out); rxCount++; }
}

// ---------- relay S3 ----------
static void forwardUdpToUsbRaw() {
  int pktSize = udp.parsePacket();
  if (pktSize <= 0) return;
  String line;
  line.reserve(pktSize + 1);
  while (udp.available() > 0) line += (char)udp.read();
  line.trim();
  if (line.length() > 0) { Serial.println(line); rxCount++; }
}

static void sendToS3(const String& line) {
  if (!wifiUp()) return;
  udp.beginPacket(S3_IP, S3_UDP_PORT);
  udp.write((const uint8_t*)line.c_str(), line.length());
  udp.endPacket();
  txCount++;
}

static void handleSerialLine(const String& line) {
  if (telemetryTestToggle(line)) return;
  if (line.indexOf("\"wifi_scan_bridge\"") >= 0) { sendBridgeWifiScan(); return; }
  if (line.indexOf("\"bridge_config\"") >= 0) { handleBridgeConfig(line); return; }
  if (line.indexOf("\"udp_tx\"") >= 0) { sendHexUdp(line); return; }
  if (simMode) { handleCommandInSim(line); return; }
  if (mode == MODE_S3_RELAY) { sendToS3(line); return; }
  if (mode == MODE_E88_BRIDGE && wifiUp()) {
    // linhas JSON/UTF8 (ex.: comandos do companion) tambem vao ao host do bridge
    udp.beginPacket(bridgeHost.c_str(), bridgePort);
    udp.write((const uint8_t*)line.c_str(), line.length());
    udp.endPacket();
  }
}

void setup() {
  Serial.begin(115200);
  delay(200);
  prefs.begin("e88bridge", false);
  oledInit();
  oledShowStatus();
  bridgeSsid = prefs.getString("ssid", "");
  bridgePass = prefs.getString("pass", "");
  bridgeHost = prefs.getString("host", "192.168.1.1");
  bridgePort = prefs.getUShort("port", 7099);
  bridgeVideoPort = prefs.getUShort("vport", 8888);
  WiFi.mode(WIFI_STA);
  WiFi.begin(S3_AP_SSID, S3_AP_PASS);   // tenta o AP do S3 primeiro
  udp.begin(S3_UDP_PORT);
  videoUdp.begin(bridgeVideoPort);
  bootMs = millis();
}

void loop() {
  // 1) USB -> comandos/linhas
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      serialBuf.trim();
      if (serialBuf.length() > 0) handleSerialLine(serialBuf);
      serialBuf = "";
    } else if (c != '\r') {
      serialBuf += c;
      if (serialBuf.length() > 1500) serialBuf = "";
    }
  }

  unsigned long now = millis();

  // 2) maquina de papeis: S3 presente -> relay; ausente -> bridge do E88
  if (mode == MODE_INIT) {
    if (wifiUp()) {
      mode = MODE_S3_RELAY;
      emitStatus("s3_connected");
    } else if (now - bootMs > 5000) {
      mode = MODE_E88_BRIDGE;
      bridgeUpReported = false;
      if (bridgeSsid.length() > 0) startE88Wifi();
      emitStatus(bridgeSsid.length() > 0 ? "connecting" : "waiting_bridge_config");
    }
  } else if (mode == MODE_E88_BRIDGE) {
    if (wifiUp()) {
      if (!bridgeUpReported) {
        bridgeUpReported = true;
        emitStatus("connected");
        lastStatusMs = now;
      }
      forwardBridgeUdp();
      forwardBridgeVideo();
      // status periodico tambem quando conectado (base pode ter reconectado a USB depois)
      if (now - lastStatusMs > 5000) { lastStatusMs = now; emitStatus("connected"); }
    } else {
      if (bridgeUpReported) {
        bridgeUpReported = false;
        emitStatus("disconnected");
        lastStatusMs = now;
      }
      if (bridgeSsid.length() > 0 && now - lastReconnectMs > 12000) {
        // WiFi.reconnect() (sem disconnect bloqueante) evita travar o radio em loops de queda
        WiFi.reconnect();
        lastReconnectMs = now;
      }
      if (now - lastStatusMs > 8000) {
        lastStatusMs = now;
        emitStatus(bridgeSsid.length() > 0 ? "connecting" : "waiting_bridge_config");
      }
    }
  } else if (mode == MODE_S3_RELAY) {
    if (wifiUp()) forwardUdpToUsbRaw();
  }

  // 3) funcao de teste embarcada (so com telemetry_test enabled=true)
  if (simMode && now - lastSimMs >= 250) {
    lastSimMs = now;
    telemetryTestStep();
  }
  // 4) OLED: atualiza status a cada 500 ms (papel, wifi/IP, TX/RX)
  if (now - lastOledMs >= 500) {
    lastOledMs = now;
    oledShowStatus();
  }
  delay(2);
}
