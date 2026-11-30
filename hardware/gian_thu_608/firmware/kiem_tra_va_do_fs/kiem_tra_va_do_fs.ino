/*
  KIEM TRA CAM BIEN + DO fs THAT - gian thu vong bi 608
  Doc ket qua bang Serial Monitor, toc do 9600.
  Piezo: ADC continuous GPIO34 @ 20 kHz (giong firmware chinh)
  Mic  : INMP441 I2S (SCK 14, WS 15, SD 32) @ 16 kHz
  IR   : GPIO27, 1 xung/vong
  fs do bang dong ho esp_timer (thach anh 40 MHz) tren chinh ESP32.
*/
#include <Arduino.h>
#include "esp_adc/adc_continuous.h"
#include "driver/i2s_std.h"
#include "esp_timer.h"

#define PIEZO_FS   20000
#define MIC_FS     16000
#define FRAME      256
#define PIN_IR     27
#define USE_MIC    1

static adc_continuous_handle_t adcH = nullptr;
static i2s_chan_handle_t micH = nullptr;
static portMUX_TYPE mux = portMUX_INITIALIZER_UNLOCKED;

static volatile uint32_t irPulses = 0, irLastUs = 0, irPeriodUs = 0;
static volatile uint32_t adcOvf = 0;

// thong ke (bao ve bang mux)
static uint64_t pCount = 0, pSum = 0; static uint32_t pN = 0, pMin = 4095, pMax = 0;
static uint64_t mCount = 0; static double mAcc = 0; static uint32_t mN = 0; static int32_t mPeak = 0;
static bool micOk = false;

void IRAM_ATTR onIr() {
  uint32_t now = micros();
  if (now - irLastUs > 2000) { irPeriodUs = now - irLastUs; irLastUs = now; irPulses++; }
}

static bool IRAM_ATTR onOvf(adc_continuous_handle_t h, const adc_continuous_evt_data_t *e, void *u) {
  adcOvf++;
  return false;
}

static void setupAdc() {
  adc_continuous_handle_cfg_t hc = {};
  hc.max_store_buf_size = 8192;
  hc.conv_frame_size = FRAME * SOC_ADC_DIGI_RESULT_BYTES;
  ESP_ERROR_CHECK(adc_continuous_new_handle(&hc, &adcH));
  adc_digi_pattern_config_t pat = {};
  pat.atten = ADC_ATTEN_DB_11;
  pat.channel = ADC_CHANNEL_6;   // GPIO34
  pat.unit = ADC_UNIT_1;
  pat.bit_width = SOC_ADC_DIGI_MAX_BITWIDTH;
  adc_continuous_config_t cfg = {};
  cfg.pattern_num = 1;
  cfg.adc_pattern = &pat;
  cfg.sample_freq_hz = PIEZO_FS;
  cfg.conv_mode = ADC_CONV_SINGLE_UNIT_1;
  cfg.format = ADC_DIGI_OUTPUT_FORMAT_TYPE1;
  ESP_ERROR_CHECK(adc_continuous_config(adcH, &cfg));
  adc_continuous_evt_cbs_t cbs = {};
  cbs.on_pool_ovf = onOvf;
  ESP_ERROR_CHECK(adc_continuous_register_event_callbacks(adcH, &cbs, nullptr));
  ESP_ERROR_CHECK(adc_continuous_start(adcH));
}

static bool setupMic() {
  i2s_chan_config_t cc = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_1, I2S_ROLE_MASTER);
  if (i2s_new_channel(&cc, nullptr, &micH) != ESP_OK) return false;
  i2s_std_config_t sc = {
    .clk_cfg  = I2S_STD_CLK_DEFAULT_CONFIG(MIC_FS),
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
  sc.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;
  if (i2s_channel_init_std_mode(micH, &sc) != ESP_OK) return false;
  return i2s_channel_enable(micH) == ESP_OK;
}

static void piezoTask(void *) {
  static uint8_t raw[FRAME * SOC_ADC_DIGI_RESULT_BYTES];
  for (;;) {
    uint32_t got = 0;
    if (adc_continuous_read(adcH, raw, sizeof(raw), &got, 1000) != ESP_OK) continue;
    uint32_t n = 0, lmin = 4095, lmax = 0; uint64_t s = 0;
    for (uint32_t i = 0; i + SOC_ADC_DIGI_RESULT_BYTES <= got; i += SOC_ADC_DIGI_RESULT_BYTES) {
      adc_digi_output_data_t *p = (adc_digi_output_data_t *)&raw[i];
      if (p->type1.channel != ADC_CHANNEL_6) continue;
      uint32_t d = p->type1.data;
      n++; s += d; if (d < lmin) lmin = d; if (d > lmax) lmax = d;
    }
    taskENTER_CRITICAL(&mux);
    pCount += n; pSum += s; pN += n;
    if (lmin < pMin) pMin = lmin;
    if (lmax > pMax) pMax = lmax;
    taskEXIT_CRITICAL(&mux);
  }
}

static void micTask(void *) {
  static int32_t buf[256];
  for (;;) {
    size_t got = 0;
    if (i2s_channel_read(micH, buf, sizeof(buf), &got, 1000) != ESP_OK) continue;
    uint32_t n = got / 4; double acc = 0; int32_t pk = 0;
    for (uint32_t i = 0; i < n; i++) {
      int32_t v = buf[i] >> 14;
      acc += (double)v * v; if (abs(v) > pk) pk = abs(v);
    }
    taskENTER_CRITICAL(&mux);
    mCount += n; mAcc += acc; mN += n; if (pk > mPeak) mPeak = pk;
    taskEXIT_CRITICAL(&mux);
  }
}

void setup() {
  Serial.begin(9600);
  delay(1000);
  Serial.println("\n=== KIEM TRA CAM BIEN + DO fs (gian 608) ===");
  pinMode(PIN_IR, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(PIN_IR), onIr, FALLING);
  setupAdc();
  Serial.println("ADC piezo: OK");
#if USE_MIC
  micOk = setupMic();
  Serial.println(micOk ? "Mic INMP441: OK" : "Mic INMP441: LOI khoi tao");
#endif
  xTaskCreatePinnedToCore(piezoTask, "piezo", 4096, nullptr, 5, nullptr, 1);
#if USE_MIC
  if (micOk) xTaskCreatePinnedToCore(micTask, "mic", 4096, nullptr, 4, nullptr, 1);
#endif
}

void loop() {
  static int64_t tBase = 0; static uint64_t pBase = 0, mBase = 0;
  delay(1000);
  int64_t now = esp_timer_get_time();
  taskENTER_CRITICAL(&mux);
  uint64_t pc = pCount, mc = mCount, ps = pSum; uint32_t pn = pN, pmin = pMin, pmax = pMax;
  double ma = mAcc; uint32_t mn = mN; int32_t mpk = mPeak;
  pSum = 0; pN = 0; pMin = 4095; pMax = 0; mAcc = 0; mN = 0; mPeak = 0;
  taskEXIT_CRITICAL(&mux);

  if (tBase == 0 && now > 3000000) { tBase = now; pBase = pc; mBase = mc; }
  double el = tBase ? (now - tBase) / 1e6 : 0;
  double fsP = el > 0 ? (pc - pBase) / el : 0;
  double fsM = el > 0 ? (mc - mBase) / el : 0;

  uint32_t per = irPeriodUs, last = irLastUs, pulses = irPulses;
  uint32_t rpm = (per > 0 && (micros() - last) < 1000000UL) ? 60000000UL / per : 0;
  const float k = 3300.0f / 4095.0f;
  uint32_t avg = pn ? ps / pn : 0;

  Serial.printf("t=%5.0fs | fs piezo=%9.2f Hz  mic=%9.2f Hz  ovf=%lu | Piezo ~%4.0f mV (min %4.0f max %4.0f dd %4.0f) | IR chan=%d xung=%lu rpm=%lu | Mic RMS %6.0f dinh %6ld\n",
    el, fsP, fsM, (unsigned long)adcOvf, avg * k, pmin * k, pmax * k, (pmax - pmin) * k,
    digitalRead(PIN_IR), (unsigned long)pulses, (unsigned long)rpm,
    mn ? sqrt(ma / mn) : 0.0, (long)mpk);
}
