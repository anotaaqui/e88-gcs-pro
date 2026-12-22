#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>

// ESP32-S3 Embedded Drone SoOP & Autonomous Assist (protocolo de comandos da base)
// Estado de radio:
//   AP_SYNC      -> SoftAP E88-S3-SYNC para o ESP32-C3 (comandos/mapa/telemetria NDJSON)
//   STA_E88_AUTO -> SoftAP OFF, STA no AP do E88 (keepalive/assist UDP)
//
// Comandos JSON aceitos via UDP (mesmos da base E88 GCS Pro):
//   arm, mode, takeoff, land, hover, rtl, emergency_stop, motor_stop_all, rc,
//   scan_step, scan_stop, nudge_right, hold, route_upload, route_start, route_stop,
//   motor_test, motor_start_all, cal_imu, cal_mag, diag_flow, diag_baro_gps, trim,
//   ekf_config, origin_set, origin_clear, pair_bind, vision_config, fw_reboot,
//   anchors, anchors_bbox, reference_map_sync.
// Resposta: {"type":"command_ack","payload":{"cmd":...,"ok":...,"reason":...}} + telemetria 1 Hz.

enum RadioState { AP_SYNC, STA_E88_AUTO };
RadioState state = AP_SYNC;

static const char* AP_SSID = "E88-S3-SYNC";
static const char* AP_PASS = "12345678";
static const char* E88_SSID = "E88PRO-XXXX";
static const char* E88_PASS = "";
static const IPAddress E88_IP(192, 168, 4, 1);
static const IPAddress C3_IP(192, 168, 10, 2);
static const uint16_t E88_UDP_PORT = 8080;
static const uint16_t C3_UDP_PORT = 4210;

WiFiUDP udp;
unsigned long lastScanMs = 0;
unsigned long lastTelemetryMs = 0;
unsigned long lastKeepaliveMs = 0;

// Estado de voo (recebido da base; o hardware/controladora E88 executa o voo real).
static bool g_armed = false;
static char g_mode[12] = "IDLE";
static float g_rc_throttle = 0.0f, g_rc_yaw = 0.0f, g_rc_pitch = 0.0f, g_rc_roll = 0.0f;
static float g_alt_target_m = 0.0f;
static bool g_scan_active = false;
static float g_scan_step_deg = 45.0f;
static int g_scan_dwell_ms = 350;
static char g_last_cmd[24] = "";

// Referencias embarcadas p/ voo autonomo: APENAS vetores de bbox [minE,minN,minU,maxE,maxN,maxU] (m, ENU).
static const int MAX_BBOX_REFS = 64;
float bboxRefs[MAX_BBOX_REFS][6];
uint8_t bboxRefCount = 0;
bool bboxRefsValid = false;

// ---------- mini parser JSON (sem biblioteca externa) ----------
static const char* json_after_key(const char* buf, const char* key) {
  if (!buf || !key) return nullptr;
  char pat[48];
  snprintf(pat, sizeof(pat), "\"%s\"", key);
  const char* p = strstr(buf, pat);
  if (!p) return nullptr;
  p += strlen(pat);
  while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
  if (*p == ':') p++;
  while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
  return p;
}

static bool json_get_str(const char* buf, const char* key, char* out, size_t n) {
  const char* p = json_after_key(buf, key);
  if (!p || *p != '"') return false;
  p++;
  size_t i = 0;
  while (*p && *p != '"' && i + 1 < n) out[i++] = *p++;
  out[i] = '\0';
  return i > 0;
}

static bool json_get_num(const char* buf, const char* key, float* out) {
  const char* p = json_after_key(buf, key);
  if (!p) return false;
  char* end = nullptr;
  float v = strtof(p, &end);
  if (end == p) return false;
  *out = v;
  return true;
}

static bool json_get_bool(const char* buf, const char* key, bool* out) {
  const char* p = json_after_key(buf, key);
  if (!p) return false;
  if (strncmp(p, "true", 4) == 0) { *out = true; return true; }
  if (strncmp(p, "false", 5) == 0) { *out = false; return true; }
  return false;
}

// ---------- envio ----------
static void sendLine(IPAddress ip, uint16_t port, const char* text) {
  udp.beginPacket(ip, port);
  udp.write((const uint8_t*)text, strlen(text));
  udp.endPacket();
}

static void sendAck(IPAddress from, uint16_t fromPort, const char* cmd, bool ok, const char* reason) {
  char out[256];
  snprintf(out, sizeof(out),
           "{\"type\":\"command_ack\",\"payload\":{\"cmd\":\"%s\",\"ok\":%s,\"reason\":\"%s\",\"armed\":%s,\"mode\":\"%s\"}}",
           cmd ? cmd : "", ok ? "true" : "false", reason ? reason : "ok",
           g_armed ? "true" : "false", g_mode);
  if (from == IPAddress(0, 0, 0, 0)) { from = C3_IP; fromPort = C3_UDP_PORT; }
  sendLine(from, fromPort, out);
}

static void sendTelemetry() {
  char out[320];
  snprintf(out, sizeof(out),
           "{\"type\":\"telemetry\",\"payload\":{\"armed\":%s,\"mode\":\"%s\",\"fw_version\":\"0.9.14\",\"chip\":\"ESP32-S3\","
           "\"radio_mode\":\"%s\",\"rc\":{\"throttle\":%.2f,\"yaw\":%.2f,\"pitch\":%.2f,\"roll\":%.2f},"
           "\"alt_target_m\":%.2f,\"scan_active\":%s,\"bbox_refs\":%u,\"last_cmd\":\"%s\"}}",
           g_armed ? "true" : "false", g_mode, state == AP_SYNC ? "AP_SYNC" : "STA_E88_AUTO",
           g_rc_throttle, g_rc_yaw, g_rc_pitch, g_rc_roll, g_alt_target_m,
           g_scan_active ? "true" : "false", (unsigned)bboxRefCount, g_last_cmd);
  if (state == AP_SYNC) sendLine(C3_IP, C3_UDP_PORT, out);
  else sendLine(E88_IP, E88_UDP_PORT, out);
}

// ---------- bbox refs (voo autonomo) ----------
static void parseBboxRefs(const char* buf) {
  const char *p = strstr(buf, "\"refs\"");
  if (!p) return;
  p = strchr(p, '[');
  if (!p) return;
  p++;
  uint8_t n = 0;
  while (*p && n < MAX_BBOX_REFS) {
    if (p[0] == ']' && p[1] == ']') break;
    if (*p == '[') {
      float v[6];
      int got = 0;
      p++;
      while (*p && got < 6) {
        while (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r' || *p == '\t') p++;
        if (*p == ']') break;
        char* end = nullptr;
        float f = strtof(p, &end);
        if (end == p) break;
        v[got++] = f;
        p = end;
      }
      if (got == 6) {
        for (int i = 0; i < 6; i++) bboxRefs[n][i] = v[i];
        n++;
      }
      while (*p && *p != ']') p++;
      if (*p == ']') p++;
    } else {
      p++;
    }
  }
  if (n > 0) {
    bboxRefCount = n;
    bboxRefsValid = true;
  }
}

// ---------- comandos da base ----------
static void resetManual() {
  g_rc_throttle = g_rc_yaw = g_rc_pitch = g_rc_roll = 0.0f;
}

static void handleCommand(const char* buf, IPAddress from, uint16_t fromPort) {
  char cmd[24] = "";
  if (!json_get_str(buf, "cmd", cmd, sizeof(cmd))) {
    sendAck(from, fromPort, "?", false, "missing_cmd");
    return;
  }
  snprintf(g_last_cmd, sizeof(g_last_cmd), "%s", cmd);
  bool ok = true;
  const char* reason = "ok";

  if (strcmp(cmd, "start") == 0 || strcmp(cmd, "unlock") == 0) {
    // ligar/parear (simula o botao do controle): arma e entra em modo manual
    g_armed = true;
    snprintf(g_mode, sizeof(g_mode), "FREE");
    g_scan_active = false;
    resetManual();
  } else if (strcmp(cmd, "lock") == 0) {
    resetManual();
  } else if (strcmp(cmd, "arm") == 0) {
    bool v = true;
    json_get_bool(buf, "arm", &v);
    g_armed = v;
    if (!v) { resetManual(); g_scan_active = false; if (strcmp(g_mode, "IDLE") != 0) strcpy(g_mode, "IDLE"); }
  } else if (strcmp(cmd, "mode") == 0) {
    char m[12] = "";
    if (json_get_str(buf, "mode", m, sizeof(m))) snprintf(g_mode, sizeof(g_mode), "%s", m);
    if (strcmp(g_mode, "FREE") != 0 && strcmp(g_mode, "IDLE") != 0 && strcmp(g_mode, "HOVER") != 0) resetManual();
  } else if (strcmp(cmd, "takeoff") == 0) {
    if (!g_armed) { ok = false; reason = "requires_armed"; }
    else {
      float alt = 1.5f;
      json_get_num(buf, "alt_m", &alt);
      g_alt_target_m = alt;
      snprintf(g_mode, sizeof(g_mode), "HOVER");
    }
  } else if (strcmp(cmd, "land") == 0) {
    snprintf(g_mode, sizeof(g_mode), "LAND");
    resetManual();
  } else if (strcmp(cmd, "hover") == 0 || strcmp(cmd, "hold") == 0) {
    snprintf(g_mode, sizeof(g_mode), "HOVER");
    resetManual();
  } else if (strcmp(cmd, "rtl") == 0) {
    snprintf(g_mode, sizeof(g_mode), "RTL");
    resetManual();
  } else if (strcmp(cmd, "emergency_stop") == 0 || strcmp(cmd, "stop_flight") == 0) {
    g_armed = false;
    snprintf(g_mode, sizeof(g_mode), "IDLE");
    g_scan_active = false;
    resetManual();
    reason = "motors_cut_warning";
  } else if (strcmp(cmd, "motor_stop_all") == 0 || strcmp(cmd, "motor_test") == 0 ||
             strcmp(cmd, "motor_start_all") == 0) {
    if (strcmp(cmd, "motor_start_all") == 0 && g_armed) { ok = false; reason = "disarm_before_motor_start_all"; }
  } else if (strcmp(cmd, "rc") == 0) {
    if (!g_armed) { ok = false; reason = "requires_armed"; resetManual(); }
    else if (!(strcmp(g_mode, "FREE") == 0 || strcmp(g_mode, "IDLE") == 0 || strcmp(g_mode, "HOVER") == 0)) {
      ok = false; reason = "rc_only_in_manual_modes"; resetManual();
    } else {
      float v = 0.0f;
      if (json_get_num(buf, "throttle", &v)) g_rc_throttle = constrain(v, -1.0f, 1.0f);
      if (json_get_num(buf, "yaw", &v)) g_rc_yaw = constrain(v, -1.0f, 1.0f);
      if (json_get_num(buf, "pitch", &v)) g_rc_pitch = constrain(v, -1.0f, 1.0f);
      if (json_get_num(buf, "roll", &v)) g_rc_roll = constrain(v, -1.0f, 1.0f);
    }
  } else if (strcmp(cmd, "scan_step") == 0) {
    float st = 45.0f; float dw = 350.0f;
    json_get_num(buf, "step_deg", &st);
    json_get_num(buf, "dwell_ms", &dw);
    g_scan_step_deg = st; g_scan_dwell_ms = (int)dw; g_scan_active = true;
  } else if (strcmp(cmd, "scan_stop") == 0) {
    g_scan_active = false;
  } else if (strcmp(cmd, "nudge_right") == 0) {
    // deslocamento lateral curto usado antes da captura 2 do par pseudo-estéreo
  } else if (strcmp(cmd, "route_upload") == 0 || strcmp(cmd, "route_start") == 0 ||
             strcmp(cmd, "route_stop") == 0) {
    if (strcmp(cmd, "route_start") == 0 && !g_armed) { ok = false; reason = "requires_armed"; }
  } else if (strcmp(cmd, "cal_imu") == 0 || strcmp(cmd, "cal_mag") == 0 ||
             strcmp(cmd, "diag_flow") == 0 || strcmp(cmd, "diag_baro_gps") == 0 ||
             strcmp(cmd, "trim") == 0 || strcmp(cmd, "ekf_config") == 0 ||
             strcmp(cmd, "origin_set") == 0 || strcmp(cmd, "origin_clear") == 0 ||
             strcmp(cmd, "pair_bind") == 0 || strcmp(cmd, "vision_config") == 0) {
    // aceitos e registrados (diagnostico/calibracao/configuracao)
  } else if (strcmp(cmd, "fw_reboot") == 0) {
    sendAck(from, fromPort, cmd, true, "rebooting");
    delay(80);
    ESP.restart();
  } else {
    ok = false; reason = "unknown_cmd";
  }
  sendAck(from, fromPort, cmd, ok, reason);
}

static void pollUdp() {
  int packetSize = udp.parsePacket();
  if (packetSize <= 0) return;
  IPAddress from = udp.remoteIP();
  uint16_t fromPort = udp.remotePort();
  char buf[2048];
  int len = udp.read(buf, (int)sizeof(buf) - 1);
  if (len <= 0) return;
  buf[len] = '\0';
  if (strstr(buf, "\"refs\"")) {
    parseBboxRefs(buf);
    return;
  }
  if (strstr(buf, "\"cmd\"")) {
    handleCommand(buf, from, fromPort);
    return;
  }
  if (strstr(buf, "reference_map_sync")) {
    sendAck(from, fromPort, "reference_map_sync", true, "stored");
  }
}

// ---------- radio ----------
void enterApSync() {
  WiFi.disconnect(true);
  WiFi.mode(WIFI_AP);
  WiFi.softAPConfig(IPAddress(192, 168, 10, 1), IPAddress(192, 168, 10, 1), IPAddress(255, 255, 255, 0));
  WiFi.softAP(AP_SSID, AP_PASS, 6);
  udp.begin(C3_UDP_PORT);
  state = AP_SYNC;
}

void enterStaE88Auto() {
  WiFi.softAPdisconnect(true);
  WiFi.enableAP(false);
  WiFi.mode(WIFI_STA);
  if (strlen(E88_PASS) > 0) WiFi.begin(E88_SSID, E88_PASS);
  else WiFi.begin(E88_SSID);
  udp.begin(E88_UDP_PORT);
  state = STA_E88_AUTO;
}

void sendWifiScanToC3() {
  int n = WiFi.scanNetworks(false, true);
  if (n <= 0) return;
  String json = "{\"type\":\"wifi_scan\",\"payload\":{\"pos\":{\"x\":0,\"y\":0,\"z\":0},\"beacons\":[";
  int limit = min(n, 16);
  for (int i = 0; i < limit; i++) {
    if (i > 0) json += ",";
    json += "{\"bssid\":\"" + WiFi.BSSIDstr(i) + "\",\"rssi\":" + String(WiFi.RSSI(i)) + "}";
  }
  json += "]}}";
  WiFi.scanDelete();
  sendLine(C3_IP, C3_UDP_PORT, json.c_str());
}

void setup() {
  Serial.begin(115200);
  enterApSync();
}

void loop() {
  pollUdp();
  unsigned long now = millis();
  if (state == AP_SYNC) {
    if (now - lastScanMs > 5000) {
      lastScanMs = now;
      sendWifiScanToC3();
    }
    if (now - lastTelemetryMs > 1000) {
      lastTelemetryMs = now;
      sendTelemetry();
    }
  } else if (state == STA_E88_AUTO && WiFi.status() == WL_CONNECTED) {
    if (now - lastKeepaliveMs > 100) {
      lastKeepaliveMs = now;
      const char* ka = "CMD_KEEPALIVE";
      sendLine(E88_IP, E88_UDP_PORT, ka);
    }
    if (now - lastTelemetryMs > 1000) {
      lastTelemetryMs = now;
      sendTelemetry();
    }
  }
  delay(10);
}
