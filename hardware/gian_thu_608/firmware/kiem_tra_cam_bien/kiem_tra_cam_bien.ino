/*
  KIỂM TRA CẢM BIẾN – giàn thử vòng bi 608
  -----------------------------------------
  Nạp file này TRƯỚC firmware chính. Kết quả in ra dạng chữ, đọc bằng
  Serial Monitor của Arduino IDE ở tốc độ 115200.

  Mỗi nửa giây in một dòng:
    Piezo  : điện áp trung bình / nhỏ nhất / lớn nhất ở GPIO34 (mV)
    IR     : mức chân GPIO27, tổng số xung, rpm
    Mic    : độ lớn RMS và đỉnh của micro INMP441

  Yêu cầu: Arduino IDE 2.x, gói "esp32 by Espressif Systems" 3.0 trở lên,
  board "ESP32 Dev Module".
*/
#include <Arduino.h>
#include "driver/i2s_std.h"

#define PIN_PIEZO   34
#define PIN_IR      27
#define USE_MIC     1        // đặt 0 nếu chưa nối micro

static i2s_chan_handle_t mic = nullptr;
static volatile uint32_t irPulses = 0, irLastUs = 0, irPeriodUs = 0;

void IRAM_ATTR onIr() {
  uint32_t now = micros();
  if (now - irLastUs > 2000) {          // bỏ dội tín hiệu
    irPeriodUs = now - irLastUs;
    irLastUs = now;
    irPulses++;
  }
}

static bool setupMic() {
  i2s_chan_config_t cc = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
  if (i2s_new_channel(&cc, nullptr, &mic) != ESP_OK) return false;
  i2s_std_config_t sc = {
    .clk_cfg  = I2S_STD_CLK_DEFAULT_CONFIG(16000),
    .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
    .gpio_cfg = {
      .mclk = I2S_GPIO_UNUSED,
      .bclk = GPIO_NUM_14,
      .ws   = GPIO_NUM_15,
      .dout = I2S_GPIO_UNUSED,
      .din  = GPIO_NUM_32,
      .invert_flags = { .mclk_inv = false, .bclk_inv = false, .ws_inv = false },
    },
  };
  sc.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;   // chân L/R của INMP441 nối GND
  if (i2s_channel_init_std_mode(mic, &sc) != ESP_OK) return false;
  return i2s_channel_enable(mic) == ESP_OK;
}

void setup() {
  Serial.begin(115200);
  delay(800);
  Serial.println();
  Serial.println("=== KIEM TRA CAM BIEN GIAN 608 ===");

  analogReadResolution(12);
  analogSetPinAttenuation(PIN_PIEZO, ADC_11db);

  pinMode(PIN_IR, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(PIN_IR), onIr, FALLING);

#if USE_MIC
  Serial.println(setupMic() ? "Mic INMP441: khoi tao OK" : "Mic INMP441: LOI khoi tao I2S");
#endif
}

void loop() {
  // ---- Piezo: đọc nhanh 1000 mẫu ----
  uint32_t sum = 0, vmin = 4000, vmax = 0;
  for (int i = 0; i < 1000; i++) {
    uint32_t mv = analogReadMilliVolts(PIN_PIEZO);
    sum += mv;
    if (mv < vmin) vmin = mv;
    if (mv > vmax) vmax = mv;
  }
  uint32_t vavg = sum / 1000;

  // ---- IR ----
  noInterrupts();
  uint32_t pulses = irPulses, period = irPeriodUs, last = irLastUs;
  interrupts();
  uint32_t rpm = (period > 0 && (micros() - last) < 1000000UL) ? 60000000UL / period : 0;
  int level = digitalRead(PIN_IR);

  // ---- Mic ----
  double rms = 0;
  int32_t peak = 0;
  bool micOk = false;
#if USE_MIC
  static int32_t buf[1024];
  size_t got = 0;
  if (mic && i2s_channel_read(mic, buf, sizeof(buf), &got, 200) == ESP_OK && got > 0) {
    int n = got / sizeof(int32_t);
    double acc = 0;
    int64_t mean = 0;
    for (int i = 0; i < n; i++) mean += (buf[i] >> 14);
    mean /= n;
    for (int i = 0; i < n; i++) {
      int32_t v = (buf[i] >> 14) - (int32_t)mean;
      acc += (double)v * v;
      if (abs(v) > peak) peak = abs(v);
    }
    rms = sqrt(acc / n);
    micOk = true;
  }
#endif

  Serial.printf("Piezo TB %4lu mV (min %4lu, max %4lu, dao dong %4lu) | IR chan=%d xung=%lu rpm=%lu",
                (unsigned long)vavg, (unsigned long)vmin, (unsigned long)vmax,
                (unsigned long)(vmax - vmin), level, (unsigned long)pulses, (unsigned long)rpm);
#if USE_MIC
  if (micOk) Serial.printf(" | Mic RMS %6.0f dinh %6ld\n", rms, (long)peak);
  else       Serial.println(" | Mic: KHONG CO DU LIEU");
#else
  Serial.println();
#endif
  delay(400);
}
