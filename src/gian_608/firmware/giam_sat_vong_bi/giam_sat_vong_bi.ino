/*
  Firmware ESP32 cho gian thu vong bi 608 (ban dung that)
  Piezo GPIO34 (ADC continuous 20 kHz) | INMP441 I2S (SCK14, WS15, SD32) 16 kHz | IR GPIO27
  Gui ve may tinh qua USB serial 1.000.000 baud, goi nhi phan:
    'B''R''G' | kieu(1) | n(uint16) | seq(uint32) | n x int16   (little-endian)
    kieu 1 = piezo, 2 = mic, 3 = rpm (n = 1)
*/
#include <Arduino.h>
#include "esp_adc/adc_continuous.h"
#include "driver/i2s_std.h"

#define BAUD           1000000   // ha tu 2000000: o 2M Windows+CH340 hong ~10% byte (probe 30/11)
#define PIEZO_FS       20000
#define MIC_FS         16000
#define FRAME_SAMPLES  256
#define PIN_IR         27
#define USE_MIC        1
#define MIC_SHIFT      16
#define PIN_LED        2       // den xanh tren board (chan D2)
#define RPM_LO         1730    // dai toc do muc tieu (giong CWRU)
#define RPM_HI         1797

static adc_continuous_handle_t adcHandle = nullptr;
static i2s_chan_handle_t micHandle = nullptr;
static SemaphoreHandle_t txLock;
static volatile uint32_t irLastUs = 0, irPeriodUs = 0;
static volatile int16_t curRpm = 0;

void IRAM_ATTR onIrPulse() {
  uint32_t now = micros();
  uint32_t dt = now - irLastUs;
  if (dt > 2000) { irPeriodUs = dt; irLastUs = now; }
}

static void sendFrame(uint8_t type, uint32_t seq, const int16_t *data, uint16_t n) {
  uint8_t head[10] = {'B', 'R', 'G', type,
                      (uint8_t)(n & 0xFF), (uint8_t)(n >> 8),
                      (uint8_t)(seq & 0xFF), (uint8_t)(seq >> 8), (uint8_t)(seq >> 16), (uint8_t)(seq >> 24)};
  xSemaphoreTake(txLock, portMAX_DELAY);
  Serial.write(head, sizeof(head));
  Serial.write((const uint8_t *)data, n * sizeof(int16_t));
  xSemaphoreGive(txLock);
}

static void setupAdc() {
  adc_continuous_handle_cfg_t hc = {};
  hc.max_store_buf_size = 8192;
  hc.conv_frame_size = FRAME_SAMPLES * SOC_ADC_DIGI_RESULT_BYTES;
  ESP_ERROR_CHECK(adc_continuous_new_handle(&hc, &adcHandle));
  adc_digi_pattern_config_t pat = {};
  pat.atten = ADC_ATTEN_DB_11;
  pat.channel = ADC_CHANNEL_6;
  pat.unit = ADC_UNIT_1;
  pat.bit_width = SOC_ADC_DIGI_MAX_BITWIDTH;
  adc_continuous_config_t cfg = {};
  cfg.pattern_num = 1;
  cfg.adc_pattern = &pat;
  cfg.sample_freq_hz = PIEZO_FS;
  cfg.conv_mode = ADC_CONV_SINGLE_UNIT_1;
  cfg.format = ADC_DIGI_OUTPUT_FORMAT_TYPE1;
  ESP_ERROR_CHECK(adc_continuous_config(adcHandle, &cfg));
  ESP_ERROR_CHECK(adc_continuous_start(adcHandle));
}

static void piezoTask(void *) {
  static uint8_t raw[FRAME_SAMPLES * SOC_ADC_DIGI_RESULT_BYTES];
  static int16_t out[FRAME_SAMPLES];
  uint32_t seq = 0; uint16_t n = 0;
  for (;;) {
    uint32_t got = 0;
    if (adc_continuous_read(adcHandle, raw, sizeof(raw), &got, 1000) != ESP_OK) continue;
    for (uint32_t i = 0; i + SOC_ADC_DIGI_RESULT_BYTES <= got; i += SOC_ADC_DIGI_RESULT_BYTES) {
      adc_digi_output_data_t *p = (adc_digi_output_data_t *)&raw[i];
      if (p->type1.channel != ADC_CHANNEL_6) continue;
      out[n++] = (int16_t)(((int)p->type1.data - 2048) * 16);
      if (n == FRAME_SAMPLES) { sendFrame(1, seq, out, n); seq += n; n = 0; }
    }
  }
}

static bool setupMic() {
  i2s_chan_config_t cc = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_1, I2S_ROLE_MASTER);
  if (i2s_new_channel(&cc, nullptr, &micHandle) != ESP_OK) return false;
  i2s_std_config_t sc = {
    .clk_cfg  = I2S_STD_CLK_DEFAULT_CONFIG(MIC_FS),
    .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
    .gpio_cfg = {
      .mclk = I2S_GPIO_UNUSED, .bclk = GPIO_NUM_14, .ws = GPIO_NUM_15,
      .dout = I2S_GPIO_UNUSED, .din = GPIO_NUM_32,
      .invert_flags = { .mclk_inv = false, .bclk_inv = false, .ws_inv = false },
    },
  };
  sc.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;
  if (i2s_channel_init_std_mode(micHandle, &sc) != ESP_OK) return false;
  return i2s_channel_enable(micHandle) == ESP_OK;
}

static void micTask(void *) {
  static int32_t raw[FRAME_SAMPLES];
  static int16_t out[FRAME_SAMPLES];
  uint32_t seq = 0;
  for (;;) {
    size_t got = 0;
    if (i2s_channel_read(micHandle, raw, sizeof(raw), &got, 1000) != ESP_OK) continue;
    uint16_t n = got / sizeof(int32_t);
    for (uint16_t i = 0; i < n; i++) {
      int32_t v = raw[i] >> MIC_SHIFT;
      out[i] = (int16_t)constrain(v, -32768, 32767);
    }
    if (n) { sendFrame(2, seq, out, n); seq += n; }
  }
}

static void rpmTask(void *) {
  uint32_t seq = 0;
  for (;;) {
    vTaskDelay(pdMS_TO_TICKS(250));
    uint32_t period = irPeriodUs, last = irLastUs;
    int16_t rpm = 0;
    if (period > 0 && (micros() - last) < 1000000UL) rpm = (int16_t)(60000000UL / period);
    curRpm = rpm;
    sendFrame(3, seq++, &rpm, 1);
  }
}

/* Den D2 bao toc do (khong can nhin may tinh):
   sang lien tuc = dung dai 1730-1797 rpm | nhay cham = thap qua, van TANG
   nhay nhanh = cao qua, van GIAM | tat = truc dung */
static void ledTask(void *) {
  uint32_t t = 0;
  for (;;) {
    int r = curRpm;
    bool on;
    if (r == 0) on = false;
    else if (r >= RPM_LO && r <= RPM_HI) on = true;
    else if (r < RPM_LO) on = (t / 10) % 2;   // 500 ms
    else on = (t / 2) % 2;                     // 100 ms
    digitalWrite(PIN_LED, on);
    t++;
    vTaskDelay(pdMS_TO_TICKS(50));
  }
}

void setup() {
  Serial.setTxBufferSize(16384);
  Serial.begin(BAUD);
  txLock = xSemaphoreCreateMutex();
  pinMode(PIN_LED, OUTPUT);
  pinMode(PIN_IR, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(PIN_IR), onIrPulse, FALLING);
  setupAdc();
  bool micOk = false;
#if USE_MIC
  micOk = setupMic();
#endif
  xTaskCreatePinnedToCore(piezoTask, "piezo", 4096, nullptr, 5, nullptr, 1);
  if (micOk) xTaskCreatePinnedToCore(micTask, "mic", 4096, nullptr, 4, nullptr, 1);
  xTaskCreatePinnedToCore(rpmTask, "rpm", 2048, nullptr, 3, nullptr, 0);
  xTaskCreatePinnedToCore(ledTask, "led", 2048, nullptr, 1, nullptr, 0);
}

void loop() { vTaskDelay(pdMS_TO_TICKS(1000)); }
