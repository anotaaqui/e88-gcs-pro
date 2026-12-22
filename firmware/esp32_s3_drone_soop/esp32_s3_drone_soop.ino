#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>

// ESP32-S3 Embedded Drone SoOP & Autonomous Assist
// State machine:
//   AP_SYNC      -> SoftAP active for ESP32-C3 sync (map/mission/burst upload)
//   STA_E88_AUTO -> SoftAP OFF, connected as STA to E88 AP (192.168.4.1:8080)

enum RadioState { AP_SYNC, STA_E88_AUTO };
RadioState state = AP_SYNC;

static const char* AP_SSID = "E88-S3-SYNC";
static const char* AP_PASS = "12345678";
static const char* E88_SSID = "E88PRO-XXXX";
static const char* E88_PASS = "";
static const IPAddress E88_IP(192, 168, 4, 1);
static const uint16_t E88_UDP_PORT = 8080;
static const uint16_t C3_UDP_PORT = 4210;

WiFiUDP udp;
unsigned long lastScanMs = 0;

// Referencias embarcadas p/ voo autonomo: APENAS vetores de bbox [minE,minN,minU,maxE,maxN,maxU] (m, ENU).
// Sem nuvem, sem malha, sem imagens: cada vetor serve de referencia (localizacao) e de obstaculo.
static const int MAX_BBOX_REFS = 64;
float bboxRefs[MAX_BBOX_REFS][6];
uint8_t bboxRefCount = 0;
bool bboxRefsValid = false;

void pollBboxRefsUdp() {
  int packetSize = udp.parsePacket();
  if (packetSize <= 0) return;
  char buf[2048];
  int len = udp.read(buf, (int)sizeof(buf) - 1);
  if (len <= 0) return;
  buf[len] = '\0';
  char *p = strstr(buf, "\"refs\"");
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
        char *end = nullptr;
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

void enterApSync() {
  WiFi.disconnect(true);
  WiFi.mode(WIFI_AP);
  WiFi.softAPConfig(IPAddress(192, 168, 10, 1), IPAddress(192, 168, 10, 1), IPAddress(255, 255, 255, 0));
  WiFi.softAP(AP_SSID, AP_PASS, 6);
  udp.begin(C3_UDP_PORT);
  state = AP_SYNC;
}

void enterStaE88Auto() {
  // Turn off own AP during autonomous flight to avoid channel contention with E88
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
  udp.beginPacket(IPAddress(192, 168, 10, 2), C3_UDP_PORT);
  udp.write((const uint8_t*)json.c_str(), json.length());
  udp.endPacket();
}

void setup() {
  Serial.begin(115200);
  enterApSync();
}

void loop() {
  pollBboxRefsUdp();
  unsigned long now = millis();
  if (state == AP_SYNC && now - lastScanMs > 5000) {
    lastScanMs = now;
    sendWifiScanToC3();
  } else if (state == STA_E88_AUTO && WiFi.status() == WL_CONNECTED) {
    // Keepalive / autonomous assist UDP packet to E88
    const char* ka = "CMD_KEEPALIVE";
    udp.beginPacket(E88_IP, E88_UDP_PORT);
    udp.write((const uint8_t*)ka, strlen(ka));
    udp.endPacket();
  }
  delay(50);
}
