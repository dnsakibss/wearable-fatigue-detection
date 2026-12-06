/*
   ============================================================
   WEARABLE FATIGUE DETECTION SYSTEM - v2 (revision firmware)
   ============================================================

   ESP32 + MAX30102 + MPU6050 + AD8232 ECG + LED + Buzzer + Button

   What changed from v1, and which reviewer point each change answers:

   1. ECG is sampled at a true, fixed 250 Hz by its own FreeRTOS task
      (vTaskDelayUntil, 4 ms period), so serial printing, I2C reads and
      WiFi no longer slow it down. Every sample carries a sequence number,
      so dropped samples are detectable.                       -> point (e)
   2. RECORD_MODE (default) turns WiFi/cloud OFF while collecting data and
      streams raw ECG at 921600 baud to ml/logger.py.          -> point (e)
   3. Every R-R interval is streamed, cleaned (range + 25 % jump rule),
      and HRV is computed as RMSSD and SDNN over a 60 s window.
   4. Motion uses DYNAMIC acceleration (gravity removed with a low-pass
      estimate per axis) plus gyro magnitude, instead of raw |a| ~ 9.8.
   5. Features are relative to the person's own seated baseline
      (HR ratio, log RMSSD ratio, ...), so one model works across people.
   6. The fixed rule "BPM < 55 or HRV < 15 -> buzzer" is REMOVED. The
      buzzer is driven by an on-device logistic-regression model whose
      coefficients are exported by ml/train_loso.py into model_params.h,
      with a 30 s persistence rule.                             -> point (b)
   7. On-device inference time is measured and logged (infer_us).

   ------------------------------------------------------------
   MODES
   ------------------------------------------------------------
   RECORD_MODE 1  data collection. WiFi off, raw ECG streamed, buzzer
                  never sounds (so alerts cannot influence the subject).
                  Phases (baseline / task / recovery) are set by the
                  laptop logger with single-character commands.
   RECORD_MODE 0  live use. Automatic 5-minute seated baseline after
                  power-on, then monitoring with on-device inference,
                  buzzer alerts and optional ThingSpeak/Telegram.

   Serial commands (sent by ml/logger.py):
     'B' baseline start   'T' task start   'R' recovery start
     'I' idle             'H' print column header

   Output lines (CSV, one record per line):
     E,seq,t_ms,raw,flags        raw ECG, 250 Hz (flags: 1=peak 2=leads-off 4=button)
     R,t_ms,rr_ms,accepted       every detected R-R interval
     S,...                       1 Hz summary + features + model output (see 'H')
     #...                        info/warning messages

   Wiring is unchanged from v1 (see header of v1 sketch).
   Copy secrets.h into this sketch folder as well.
   ============================================================
*/

#include <Wire.h>
#include <math.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>

#include "MAX30105.h"
#include "heartRate.h"
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>

#include "secrets.h"
#include "model_params.h"


// ============================================================
// MODE SWITCHES
// ============================================================

#define RECORD_MODE 1          // 1 = data collection, 0 = live monitoring

#if RECORD_MODE
  #define USE_WIFI        0
  #define STREAM_ECG      1
  #define ALERTS_ENABLED  0
#else
  #define USE_WIFI        1
  #define STREAM_ECG      0
  #define ALERTS_ENABLED  1
#endif

#define USE_THINGSPEAK 1       // only used when USE_WIFI is 1
#define USE_TELEGRAM   0

#define SERIAL_BAUD 921600     // 115200 is too slow for a 250 Hz raw stream


// ============================================================
// PINS (same as v1)
// ============================================================

#define SDA_PIN        21
#define SCL_PIN        22
#define LED_PIN         4
#define BUZZER_PIN      5
#define ECG_PIN        34
#define LO_PLUS_PIN    35
#define LO_MINUS_PIN   32
#define BUTTON_PIN     33
#define FINGER_LED_PIN 25
#define ECG_LED_PIN    26


// ============================================================
// TIMING AND ANALYSIS CONSTANTS
// ============================================================

const uint32_t ECG_PERIOD_MS     = 4;      // 250 Hz
const uint32_t IMU_PERIOD_MS     = 20;     // 50 Hz
const uint32_t TEMP_PERIOD_MS    = 5000;
const int      WINDOW_S          = 60;     // feature window
const int      MIN_RR_IN_WINDOW  = 20;     // need >= 20 clean beats in 60 s
const int      BASELINE_SKIP_S   = 60;     // ignore first 60 s of baseline (window filling)
const int      MIN_BASELINE_S    = 60;     // need >= 60 valid baseline seconds
const int      LIVE_BASELINE_S   = 300;    // live mode: 5-minute seated baseline
const int      ALERT_HOLD_S      = 30;     // p must stay above threshold this long
const float    GRAVITY_ALPHA     = 0.02f;  // per-axis gravity low-pass at 50 Hz (~1 s)

// ECG R-peak detector (same logic as v1; tune with the Serial Plotter)
const int      ECG_PEAK_THRESHOLD = 80;
const int      ECG_RESET_THRESHOLD = 25;
const uint32_t ECG_REFRACTORY_MS  = 300;


// ============================================================
// CLOUD (live mode only)
// ============================================================

const char* WIFI_SSID     = SECRET_WIFI_SSID;
const char* WIFI_PASSWORD = SECRET_WIFI_PASSWORD;
const char* THINGSPEAK_WRITE_API_KEY = SECRET_THINGSPEAK_WRITE_API_KEY;
const char* TELEGRAM_BOT_TOKEN = SECRET_TELEGRAM_BOT_TOKEN;
const char* TELEGRAM_CHAT_ID   = SECRET_TELEGRAM_CHAT_ID;
const uint32_t SEND_INTERVAL_MS      = 20000;
const uint32_t WIFI_RETRY_MS         = 10000;
const uint32_t TELEGRAM_COOLDOWN_MS  = 60000;


// ============================================================
// SENSORS
// ============================================================

MAX30105 particleSensor;
Adafruit_MPU6050 mpu;


// ============================================================
// ECG TASK -> MAIN LOOP QUEUES
// ============================================================

struct EcgSample { uint32_t seq; uint32_t tMs; uint16_t raw; uint8_t flags; };
struct RrEvent   { uint32_t tMs; uint16_t rrMs; };

QueueHandle_t ecgQueue;
QueueHandle_t rrQueue;
volatile uint32_t queueDrops = 0;
volatile bool ecgLeadsOffNow = true;

// detector state - touched only by the ECG task
static float    ecgBaseline = 0;
static bool     ecgBaselineInit = false;
static bool     ecgAbove = false;
static uint32_t ecgLastPeak = 0;


// ============================================================
// PHASES
// ============================================================

enum Phase : uint8_t { PH_IDLE = 0, PH_BASELINE = 1, PH_TASK = 2, PH_RECOVERY = 3 };
Phase phase = PH_IDLE;
int   phaseSeconds = 0;


// ============================================================
// PPG
// ============================================================

const byte RATE_SIZE = 4;
byte  rates[RATE_SIZE];
byte  rateSpot = 0;
uint32_t lastPpgBeat = 0;
int   beatAvg = 0;
bool  fingerDetected = false;
int   ppgSec[WINDOW_S];             // per-second PPG BPM (0 = invalid)


// ============================================================
// RR BUFFER (clean beats only)
// ============================================================

const int RR_BUF = 256;
uint32_t rrT[RR_BUF];
uint16_t rrV[RR_BUF];
bool     rrConsec[RR_BUF];          // true if the previous detected beat was also accepted
int      rrHead = 0, rrCount = 0;
uint16_t lastAcceptedRr = 0;
int      rejectStreak = 0;
bool     prevRrAccepted = false;


// ============================================================
// IMU
// ============================================================

float gX = 0, gY = 0, gZ = 0;
bool  gInit = false;
double secAccSum = 0, secAccSq = 0, secGyroSum = 0;
int    secImuN = 0;
double winAccSum[WINDOW_S], winAccSq[WINDOW_S], winGyroSum[WINDOW_S];
int    winImuN[WINDOW_S];
int    winPos = 0, winFilled = 0;


// ============================================================
// BASELINE + MODEL STATE
// ============================================================

double baseSumHr = 0, baseSumRmssd = 0, baseSumSdnn = 0, baseSumTemp = 0;
int    baseN = 0;
bool   baseOk = false;
float  baseHr = NAN, baseRmssd = NAN, baseSdnn = NAN, baseTemp = NAN;

float  skinTemp = NAN;
bool   buttonLatch = false;
int    aboveCount = 0;
bool   alertOn = false;


// ============================================================
// TIMERS
// ============================================================

uint32_t lastImuMs = 0, lastTempMs = 0, lastSecondMs = 0;
uint32_t lastSendMs = 0, lastWiFiTryMs = 0, lastTelegramMs = 0;

// last-second values kept for cloud upload
float lastHr60 = NAN, lastRmssd60 = NAN, lastAct60 = NAN, lastP = NAN;


// ============================================================
// FORWARD DECLARATIONS
// ============================================================

void ecgTask(void* arg);
bool detectEcgPeak(int sample, uint32_t now, uint32_t &rrOut);
void resetEcgDetector();
void handleSerialCommands();
void setPhase(Phase p);
void drainEcgQueue();
void drainRrQueue();
void readPpg();
void readImuIfDue();
void onSecondTick();
void printHeader();
void connectWiFi();
void sendThingSpeak(float hr60, float act60, float rmssd60, float p, bool alert);
void sendTelegramAlert(String message);
String urlEncode(String str);
void blinkError();


// ============================================================
// SETUP
// ============================================================

void setup() {
  Serial.setTxBufferSize(4096);
  Serial.begin(SERIAL_BAUD);
  delay(500);

  pinMode(LED_PIN, OUTPUT);        digitalWrite(LED_PIN, LOW);
  pinMode(BUZZER_PIN, OUTPUT);     digitalWrite(BUZZER_PIN, LOW);
  pinMode(LO_PLUS_PIN, INPUT);
  pinMode(LO_MINUS_PIN, INPUT);
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  pinMode(FINGER_LED_PIN, OUTPUT); digitalWrite(FINGER_LED_PIN, LOW);
  pinMode(ECG_LED_PIN, OUTPUT);    digitalWrite(ECG_LED_PIN, LOW);
  analogSetPinAttenuation(ECG_PIN, ADC_11db);

  Wire.begin(SDA_PIN, SCL_PIN);

  if (!particleSensor.begin(Wire, I2C_SPEED_FAST)) {
    Serial.println("#ERROR MAX30102 not found");
    while (true) blinkError();
  }
  particleSensor.setup();                      // 400 Hz, 4x averaging -> 100 Hz FIFO
  particleSensor.setPulseAmplitudeRed(0x1F);
  particleSensor.setPulseAmplitudeGreen(0);

  if (!mpu.begin()) {
    Serial.println("#ERROR MPU6050 not found");
    while (true) blinkError();
  }
  mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
  mpu.setGyroRange(MPU6050_RANGE_500_DEG);
  mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);

  for (int i = 0; i < WINDOW_S; i++) {
    ppgSec[i] = 0; winAccSum[i] = 0; winAccSq[i] = 0; winGyroSum[i] = 0; winImuN[i] = 0;
  }

#if USE_WIFI
  connectWiFi();
#else
  WiFi.mode(WIFI_OFF);
#endif

  ecgQueue = xQueueCreate(512, sizeof(EcgSample));   // ~2 s of ECG
  rrQueue  = xQueueCreate(64,  sizeof(RrEvent));
  // Pinned to core 1 above the Arduino loop priority, away from the WiFi stack on core 0
  xTaskCreatePinnedToCore(ecgTask, "ecg250", 4096, NULL, 5, NULL, 1);

  Serial.printf("#FW v2 record_mode=%d model_ready=%d ecg_hz=%d\n",
                RECORD_MODE, MODEL_READY, (int)(1000 / ECG_PERIOD_MS));
  printHeader();

#if !RECORD_MODE
  setPhase(PH_BASELINE);      // live mode: sit still for 5 minutes after power-on
  Serial.println("#Live mode: sit still, 5-minute baseline started");
#endif

  lastSecondMs = millis();
}


// ============================================================
// MAIN LOOP (everything except ECG sampling)
// ============================================================

void loop() {
  handleSerialCommands();
  drainEcgQueue();
  drainRrQueue();
  readPpg();
  readImuIfDue();

  if (millis() - lastTempMs >= TEMP_PERIOD_MS) {
    lastTempMs = millis();
    skinTemp = particleSensor.readTemperature();   // MAX30102 die temperature
  }

  if (digitalRead(BUTTON_PIN) == LOW) buttonLatch = true;

  digitalWrite(FINGER_LED_PIN, fingerDetected ? HIGH : LOW);
  digitalWrite(ECG_LED_PIN, ecgLeadsOffNow ? LOW : HIGH);

  if (millis() - lastSecondMs >= 1000) {
    lastSecondMs += 1000;
    onSecondTick();
  }

#if USE_WIFI
  if (WiFi.status() != WL_CONNECTED && millis() - lastWiFiTryMs >= WIFI_RETRY_MS) {
    lastWiFiTryMs = millis();
    connectWiFi();
  }
  if (USE_THINGSPEAK && millis() - lastSendMs >= SEND_INTERVAL_MS) {
    lastSendMs = millis();
    sendThingSpeak(lastHr60, lastAct60, lastRmssd60, lastP, alertOn);
  }
#endif

  delay(1);
}


// ============================================================
// ECG TASK: fixed 250 Hz sampling + R-peak detection
// ============================================================

void ecgTask(void* arg) {
  TickType_t lastWake = xTaskGetTickCount();
  uint32_t seq = 0;

  for (;;) {
    vTaskDelayUntil(&lastWake, pdMS_TO_TICKS(ECG_PERIOD_MS));
    uint32_t now = millis();

    bool leadsOff = (digitalRead(LO_PLUS_PIN) == HIGH) || (digitalRead(LO_MINUS_PIN) == HIGH);
    bool button   = (digitalRead(BUTTON_PIN) == LOW);
    ecgLeadsOffNow = leadsOff;

    uint16_t raw = 0;
    bool peak = false;

    if (!leadsOff) {
      raw = analogRead(ECG_PIN);
      uint32_t rr = 0;
      peak = detectEcgPeak(raw, now, rr);
      if (rr > 0) {
        RrEvent e = { now, (uint16_t)(rr > 65535 ? 65535 : rr) };
        if (xQueueSend(rrQueue, &e, 0) != pdTRUE) queueDrops++;
      }
    } else {
      resetEcgDetector();
    }

#if STREAM_ECG
    EcgSample s = { seq, now, raw,
                    (uint8_t)((peak ? 1 : 0) | (leadsOff ? 2 : 0) | (button ? 4 : 0)) };
    if (xQueueSend(ecgQueue, &s, 0) != pdTRUE) queueDrops++;   // the seq gap shows it offline
#endif
    seq++;
  }
}

bool detectEcgPeak(int sample, uint32_t now, uint32_t &rrOut) {
  rrOut = 0;
  if (!ecgBaselineInit) { ecgBaseline = sample; ecgBaselineInit = true; }
  ecgBaseline = ecgBaseline * 0.995f + sample * 0.005f;
  int sig = abs((int)(sample - ecgBaseline));

  bool peak = false;
  if (sig > ECG_PEAK_THRESHOLD && !ecgAbove) {
    ecgAbove = true;
    if (ecgLastPeak == 0) {
      ecgLastPeak = now;
      peak = true;
    } else if (now - ecgLastPeak > ECG_REFRACTORY_MS) {
      rrOut = now - ecgLastPeak;
      ecgLastPeak = now;
      peak = true;
    }
  }
  if (sig < ECG_RESET_THRESHOLD) ecgAbove = false;
  return peak;
}

void resetEcgDetector() {
  ecgBaselineInit = false;
  ecgAbove = false;
  ecgLastPeak = 0;
}


// ============================================================
// SERIAL COMMANDS FROM THE LOGGER
// ============================================================

void handleSerialCommands() {
  while (Serial.available()) {
    char c = (char)Serial.read();
    switch (c) {
      case 'B': setPhase(PH_BASELINE); break;
      case 'T': setPhase(PH_TASK);     break;
      case 'R': setPhase(PH_RECOVERY); break;
      case 'I': setPhase(PH_IDLE);     break;
      case 'H': printHeader();         break;
      default: break;
    }
  }
}

void setPhase(Phase p) {
  // Leaving a baseline phase: freeze the personal baseline
  if (phase == PH_BASELINE && p != PH_BASELINE) {
    if (baseN >= MIN_BASELINE_S) {
      baseHr    = baseSumHr / baseN;
      baseRmssd = baseSumRmssd / baseN;
      baseSdnn  = baseSumSdnn / baseN;
      baseTemp  = baseSumTemp / baseN;
      baseOk    = true;
      Serial.printf("#BASELINE_OK n=%d hr=%.1f rmssd=%.1f sdnn=%.1f temp=%.2f\n",
                    baseN, baseHr, baseRmssd, baseSdnn, baseTemp);
    } else {
      baseOk = false;
      Serial.printf("#BASELINE_FAILED only %d valid seconds (need %d) - repeat baseline\n",
                    baseN, MIN_BASELINE_S);
    }
  }
  // Entering a baseline phase: start a fresh baseline
  if (p == PH_BASELINE) {
    baseSumHr = baseSumRmssd = baseSumSdnn = baseSumTemp = 0;
    baseN = 0;
    baseOk = false;
  }
  phase = p;
  phaseSeconds = 0;
  aboveCount = 0;
  alertOn = false;
  Serial.printf("#PHASE %d t_ms=%lu\n", (int)p, (unsigned long)millis());
}


// ============================================================
// QUEUE DRAINING
// ============================================================

void drainEcgQueue() {
#if STREAM_ECG
  EcgSample s;
  int n = 0;
  while (n < 64 && xQueueReceive(ecgQueue, &s, 0) == pdTRUE) {
    Serial.printf("E,%lu,%lu,%u,%u\n", (unsigned long)s.seq, (unsigned long)s.tMs,
                  (unsigned)s.raw, (unsigned)s.flags);
    n++;
  }
#endif
}

void drainRrQueue() {
  RrEvent e;
  while (xQueueReceive(rrQueue, &e, 0) == pdTRUE) {
    uint16_t rr = e.rrMs;
    bool inRange = (rr >= 300 && rr <= 2000);
    bool smooth  = (lastAcceptedRr == 0) ||
                   (fabsf((float)rr - (float)lastAcceptedRr) <= 0.25f * lastAcceptedRr);
    bool accepted = inRange && smooth;

    if (accepted) {
      rrT[rrHead] = e.tMs;
      rrV[rrHead] = rr;
      rrConsec[rrHead] = prevRrAccepted;
      rrHead = (rrHead + 1) % RR_BUF;
      if (rrCount < RR_BUF) rrCount++;
      lastAcceptedRr = rr;
      rejectStreak = 0;
    } else if (++rejectStreak >= 5) {
      lastAcceptedRr = 0;      // lost lock: accept the next in-range beat
      rejectStreak = 0;
    }
    prevRrAccepted = accepted;
    Serial.printf("R,%lu,%u,%d\n", (unsigned long)e.tMs, (unsigned)rr, accepted ? 1 : 0);
  }
}


// ============================================================
// PPG (non-blocking FIFO read)
// ============================================================

void readPpg() {
  particleSensor.check();
  while (particleSensor.available()) {
    long ir = particleSensor.getFIFOIR();
    particleSensor.nextSample();

    fingerDetected = ir > 50000;
    if (!fingerDetected) {
      beatAvg = 0;
      for (byte i = 0; i < RATE_SIZE; i++) rates[i] = 0;
      continue;
    }
    if (checkForBeat(ir)) {
      uint32_t now = millis();
      uint32_t delta = now - lastPpgBeat;
      lastPpgBeat = now;
      if (delta > 250 && delta < 2000) {
        float bpm = 60000.0f / delta;
        rates[rateSpot] = (byte)bpm;
        rateSpot = (rateSpot + 1) % RATE_SIZE;
        int total = 0, valid = 0;
        for (byte i = 0; i < RATE_SIZE; i++) if (rates[i] > 0) { total += rates[i]; valid++; }
        if (valid > 0) beatAvg = total / valid;
      }
    }
  }
}


// ============================================================
// IMU: dynamic acceleration (gravity removed) + gyro magnitude
// ============================================================

void readImuIfDue() {
  if (millis() - lastImuMs < IMU_PERIOD_MS) return;
  lastImuMs = millis();

  sensors_event_t a, g, t;
  mpu.getEvent(&a, &g, &t);
  float ax = a.acceleration.x, ay = a.acceleration.y, az = a.acceleration.z;

  if (!gInit) { gX = ax; gY = ay; gZ = az; gInit = true; }
  gX += GRAVITY_ALPHA * (ax - gX);
  gY += GRAVITY_ALPHA * (ay - gY);
  gZ += GRAVITY_ALPHA * (az - gZ);

  float dx = ax - gX, dy = ay - gY, dz = az - gZ;
  float dyn = sqrtf(dx * dx + dy * dy + dz * dz);
  float gyr = sqrtf(g.gyro.x * g.gyro.x + g.gyro.y * g.gyro.y + g.gyro.z * g.gyro.z);

  secAccSum += dyn;
  secAccSq  += (double)dyn * dyn;
  secGyroSum += gyr;
  secImuN++;
}


// ============================================================
// ONCE PER SECOND: window features, baseline, model, alert, S line
// ============================================================

void onSecondTick() {
  uint32_t now = millis();

  // ---- push this second's IMU + PPG into the 60 s ring ----
  winAccSum[winPos] = secAccSum;  winAccSq[winPos] = secAccSq;
  winGyroSum[winPos] = secGyroSum; winImuN[winPos] = secImuN;
  ppgSec[winPos] = fingerDetected ? beatAvg : 0;
  winPos = (winPos + 1) % WINDOW_S;
  if (winFilled < WINDOW_S) winFilled++;
  secAccSum = secAccSq = secGyroSum = 0; secImuN = 0;

  // ---- motion over 60 s ----
  double S = 0, SS = 0, G = 0; long N = 0;
  int ppgN = 0; long ppgTotal = 0;
  for (int i = 0; i < WINDOW_S; i++) {
    S += winAccSum[i]; SS += winAccSq[i]; G += winGyroSum[i]; N += winImuN[i];
    if (ppgSec[i] > 0) { ppgTotal += ppgSec[i]; ppgN++; }
  }
  float act60 = NAN, actStd60 = NAN, gyro60 = NAN;
  if (winFilled >= WINDOW_S && N > 0) {
    act60 = S / N;
    double var = SS / N - (double)act60 * act60;
    actStd60 = var > 0 ? sqrt(var) : 0;
    gyro60 = G / N;
  }
  float ppg60 = (ppgN >= WINDOW_S / 2) ? (float)ppgTotal / ppgN : NAN;

  // ---- ECG HR and HRV over 60 s of clean beats ----
  int n = 0, nDiff = 0;
  double sum = 0, sumsq = 0, sumSqDiff = 0;
  int idx = (rrHead - 1 + RR_BUF) % RR_BUF;
  for (int k = 0; k < rrCount; k++) {
    if (now - rrT[idx] > (uint32_t)WINDOW_S * 1000) break;
    double rr = rrV[idx];
    sum += rr; sumsq += rr * rr; n++;
    int older = (idx - 1 + RR_BUF) % RR_BUF;
    if (rrConsec[idx] && k + 1 < rrCount && now - rrT[older] <= (uint32_t)WINDOW_S * 1000) {
      double d = rr - (double)rrV[older];
      sumSqDiff += d * d; nDiff++;
    }
    idx = older;
  }
  float hr60 = NAN, rmssd60 = NAN, sdnn60 = NAN;
  if (n >= MIN_RR_IN_WINDOW) {
    double meanRr = sum / n;
    hr60 = 60000.0 / meanRr;
    double v = sumsq / n - meanRr * meanRr;
    sdnn60 = v > 0 ? sqrt(v) : 0;
    if (nDiff >= MIN_RR_IN_WINDOW - 1) rmssd60 = sqrt(sumSqDiff / nDiff);
  }

  // ---- baseline accumulation ----
  phaseSeconds++;
  if (phase == PH_BASELINE && phaseSeconds > BASELINE_SKIP_S &&
      !isnan(hr60) && !isnan(rmssd60) && !isnan(sdnn60) && rmssd60 > 0 && sdnn60 > 0) {
    baseSumHr += hr60; baseSumRmssd += rmssd60; baseSumSdnn += sdnn60;
    baseSumTemp += isnan(skinTemp) ? 0 : skinTemp;
    baseN++;
  }
#if !RECORD_MODE
  if (phase == PH_BASELINE && phaseSeconds >= LIVE_BASELINE_S) {
    if (baseN >= MIN_BASELINE_S) {
      setPhase(PH_TASK);
    } else {
      Serial.println("#Baseline not usable (check electrodes) - restarting baseline");
      setPhase(PH_BASELINE);
    }
  }
#endif

  // ---- features (order must match ml/train_loso.py FEATURES) ----
  float f[N_FEATURES];
  for (int i = 0; i < N_FEATURES; i++) f[i] = NAN;
  bool featOk = baseOk && !isnan(hr60) && !isnan(rmssd60) && !isnan(sdnn60) &&
                rmssd60 > 0 && sdnn60 > 0 && !isnan(act60) && !isnan(skinTemp);
  if (featOk) {
    f[0] = hr60 / baseHr - 1.0f;           // f_hr_rel
    f[1] = logf(rmssd60 / baseRmssd);      // f_ln_rmssd
    f[2] = logf(sdnn60 / baseSdnn);        // f_ln_sdnn
    f[3] = act60;                          // f_act
    f[4] = actStd60;                       // f_act_std
    f[5] = gyro60;                         // f_gyro
    f[6] = skinTemp - baseTemp;            // f_temp_d
  }

  // ---- on-device logistic regression ----
  float p = NAN;
  unsigned long inferUs = 0;
  if (featOk && MODEL_READY) {
    unsigned long t0 = micros();
    float z = MODEL_INTERCEPT;
    for (int i = 0; i < N_FEATURES; i++) z += MODEL_COEF[i] * ((f[i] - FEAT_MEAN[i]) / FEAT_SCALE[i]);
    p = 1.0f / (1.0f + expf(-z));
    inferUs = micros() - t0;
  }

  // ---- alert: probability above threshold for ALERT_HOLD_S seconds ----
  if (!isnan(p) && phase == PH_TASK && p >= MODEL_THRESHOLD) aboveCount++;
  else aboveCount = 0;
  bool newAlert = aboveCount >= ALERT_HOLD_S;
  if (newAlert && !alertOn) Serial.printf("#ALERT_ON t_ms=%lu\n", (unsigned long)now);
  alertOn = newAlert;

#if ALERTS_ENABLED
  digitalWrite(BUZZER_PIN, alertOn ? HIGH : LOW);
  digitalWrite(LED_PIN, alertOn ? HIGH : LOW);
  #if USE_WIFI && USE_TELEGRAM
  if (alertOn && now - lastTelegramMs >= TELEGRAM_COOLDOWN_MS) {
    lastTelegramMs = now;
    sendTelegramAlert("Fatigue alert. HR " + String(hr60, 0) + " bpm, p=" + String(p, 2));
  }
  #endif
#endif

  // ---- 1 Hz summary line (column names: printHeader) ----
  Serial.printf("S,%lu,%d,%d,%d,%d,%.1f,%.1f,%.1f,%.1f,%d,%.3f,%.3f,%.3f,%.2f,%d,"
                "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%d,%lu,%lu\n",
                (unsigned long)now, (int)phase, buttonLatch ? 1 : 0, ecgLeadsOffNow ? 1 : 0,
                fingerDetected ? beatAvg : 0, ppg60, hr60, rmssd60, sdnn60, n,
                act60, actStd60, gyro60, skinTemp, baseOk ? 1 : 0,
                f[0], f[1], f[2], f[3], f[4], f[5], f[6],
                p, alertOn ? 1 : 0, inferUs, (unsigned long)queueDrops);
  buttonLatch = false;

  lastHr60 = hr60; lastRmssd60 = rmssd60; lastAct60 = act60; lastP = p;
}

void printHeader() {
  Serial.println("#HEADER_S t_ms,phase,button,leads_off,ppg_bpm,ppg60,hr60,rmssd60,sdnn60,"
                 "n_rr60,act60,act_std60,gyro60,temp,base_ok,f_hr_rel,f_ln_rmssd,f_ln_sdnn,"
                 "f_act,f_act_std,f_gyro,f_temp_d,p_fatigue,alert,infer_us,q_drops");
}


// ============================================================
// WIFI / THINGSPEAK / TELEGRAM (live mode only)
// ============================================================

void connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  uint32_t start = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - start < 15000) {
    drainRrQueue();            // keep consuming beats while waiting
    delay(100);
  }
  Serial.println(WiFi.status() == WL_CONNECTED ? "#WiFi connected" : "#WiFi failed");
}

void sendThingSpeak(float hr60, float act60, float rmssd60, float p, bool alert) {
  if (WiFi.status() != WL_CONNECTED) return;
  String url = "https://api.thingspeak.com/update?api_key=" + String(THINGSPEAK_WRITE_API_KEY);
  url += "&field1=" + String(isnan(hr60) ? 0 : hr60, 1);
  url += "&field2=" + String(isnan(act60) ? 0 : act60, 3);
  url += "&field3=" + String(isnan(rmssd60) ? 0 : rmssd60, 1);
  url += "&field4=" + String(isnan(p) ? -1 : p, 3);
  url += "&field5=" + String(alert ? 1 : 0);
  url += "&field6=" + String(isnan(skinTemp) ? 0 : skinTemp, 2);
  url += "&field7=" + String((int)phase);
  HTTPClient http;
  http.begin(url);
  http.GET();
  http.end();
}

void sendTelegramAlert(String message) {
  if (WiFi.status() != WL_CONNECTED) return;
  WiFiClientSecure client;
  client.setInsecure();
  HTTPClient http;
  String url = "https://api.telegram.org/bot" + String(TELEGRAM_BOT_TOKEN) +
               "/sendMessage?chat_id=" + String(TELEGRAM_CHAT_ID) +
               "&text=" + urlEncode(message);
  http.begin(client, url);
  http.GET();
  http.end();
}

String urlEncode(String str) {
  String out = "";
  for (unsigned int i = 0; i < str.length(); i++) {
    char c = str.charAt(i);
    if (isalnum(c)) out += c;
    else if (c == ' ') out += "%20";
    else {
      out += '%';
      out += "0123456789ABCDEF"[(c >> 4) & 0xF];
      out += "0123456789ABCDEF"[c & 0xF];
    }
  }
  return out;
}

void blinkError() {
  digitalWrite(LED_PIN, HIGH); delay(200);
  digitalWrite(LED_PIN, LOW);  delay(200);
}