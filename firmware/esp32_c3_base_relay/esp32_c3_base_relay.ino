#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>

// ESP32-C3 Base Relay (USB-CDC NDJSON <-> ESP32-S3 UDP)
static const char* S3_AP_SSID = "E88-S3-SYNC";
static const char* S3_AP_PASS = "12345678";
static const IPAddress S3_IP(192, 168, 10, 1);
static const uint16_t S3_UDP_PORT = 4210;

WiFiUDP udp;
String serialBuf;

void setup() {
  Serial.begin(115200);
  delay(200);
  WiFi.mode(WIFI_STA);
  WiFi.begin(S3_AP_SSID, S3_AP_PASS);
  udp.begin(S3_UDP_PORT);
}

void loop() {
  // 1) Forward NDJSON from USB laptop to ESP32-S3
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      serialBuf.trim();
      if (serialBuf.length() > 0) {
        udp.beginPacket(S3_IP, S3_UDP_PORT);
        udp.write((const uint8_t*)serialBuf.c_str(), serialBuf.length());
        udp.endPacket();
      }
      serialBuf = "";
    } else if (c != '\r') {
      serialBuf += c;
    }
  }

  // 2) Forward UDP packets from ESP32-S3 to USB laptop as NDJSON
  int pktSize = udp.parsePacket();
  if (pktSize > 0) {
    String line;
    line.reserve(pktSize + 1);
    while (udp.available() > 0) {
      line += (char)udp.read();
    }
    line.trim();
    if (line.length() > 0) {
      Serial.println(line);
    }
  }
}
