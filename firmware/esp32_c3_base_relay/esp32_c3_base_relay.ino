#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <Preferences.h>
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

static bool wifiUp() { return WiFi.status() == WL_CONNECTED; }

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

static void emitStatus(const char* state) {
  char out[420];
  String ip = wifiUp() ? WiFi.localIP().toString() : String("-");
  snprintf(out, sizeof(out),
    "{\"type\":\"bridge_status\",\"payload\":{\"mode\":\"%s\",\"state\":\"%s\",\"wifi\":%s,\"ip\":\"%s\","
    "\"ssid\":\"%s\",\"host\":\"%s\",\"port\":%u,\"s3_ap\":\"%s\",\"sim\":%s}}",
    mode == MODE_S3_RELAY ? "s3_relay" : (mode == MODE_E88_BRIDGE ? "e88_bridge" : "init"),
    state, wifiUp() ? "true" : "false", ip.c_str(), bridgeSsid.c_str(),
    bridgeHost.c_str(), (unsigned)bridgePort, S3_AP_SSID, simMode ? "true" : "false");
  Serial.println(out);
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
    "\"armed\":%s,\"mode\":\"%s\",\"fw_version\":\"bench-c3-0.9.17\",\"chip\":\"ESP32-C3\","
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
  return true;
}

// ---------- bridge E88 (UDP binario/JSON pelos dois lados via USB) ----------
static void startE88Wifi() {
  if (bridgeSsid.length() == 0) return;
  WiFi.disconnect();
  delay(30);
  if (bridgePass.length() > 0) WiFi.begin(bridgeSsid.c_str(), bridgePass.c_str());
  else WiFi.begin(bridgeSsid.c_str());
  lastReconnectMs = millis();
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
  Serial.println(out);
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
  Serial.println(out);
}

// ---------- relay S3 ----------
static void forwardUdpToUsbRaw() {
  int pktSize = udp.parsePacket();
  if (pktSize <= 0) return;
  String line;
  line.reserve(pktSize + 1);
  while (udp.available() > 0) line += (char)udp.read();
  line.trim();
  if (line.length() > 0) Serial.println(line);
}

static void sendToS3(const String& line) {
  if (!wifiUp()) return;
  udp.beginPacket(S3_IP, S3_UDP_PORT);
  udp.write((const uint8_t*)line.c_str(), line.length());
  udp.endPacket();
}

static void handleSerialLine(const String& line) {
  if (telemetryTestToggle(line)) return;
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
      }
      forwardBridgeUdp();
      forwardBridgeVideo();
    } else {
      if (bridgeUpReported) {
        bridgeUpReported = false;
        emitStatus("disconnected");
      }
      if (bridgeSsid.length() > 0 && now - lastReconnectMs > 8000) startE88Wifi();
      if (now - lastStatusMs > 8000) { lastStatusMs = now; emitStatus("connecting"); }
    }
  } else if (mode == MODE_S3_RELAY) {
    if (wifiUp()) forwardUdpToUsbRaw();
  }

  // 3) funcao de teste embarcada (so com telemetry_test enabled=true)
  if (simMode && now - lastSimMs >= 250) {
    lastSimMs = now;
    telemetryTestStep();
  }
  delay(2);
}
