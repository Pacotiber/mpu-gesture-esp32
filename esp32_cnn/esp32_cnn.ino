// Acquisition MPU6050 à 300 Hz (comme sketchrecupdata.ino) + reconnaissance des gestes sur l'ESP32.
//
// Cœur 1 (loop) : une mesure toutes les 3333 µs, envoyée sur le port série au même format qu'avant
//   (ax:..,ay:..,...), donc le dashboard continue de marcher. Chaque groupe de 3 mesures est moyenné
//   (300 Hz -> 100 Hz) et rangé dans un tampon circulaire de 200 échantillons (2 s).
// Cœur 0 (tâche "cnn") : toutes les 200 ms, le CNN 1D quantifié (cnn_model.h, généré par export_esp32.py)
//   classe les 2 dernières secondes et écrit une ligne "pred:<classe>,conf:<probabilité>".
//
// Au démarrage, un auto-test recalcule une fenêtre connue et compare aux probabilités attendues (selftest.h).
#include <Wire.h>

#include "cnn_infer.h"
#include "selftest.h"

const int IMU = 0x68;
const unsigned long PERIODE_US = 3333;  // 300 mesures par seconde
const int PAS_PREDICTION = 20;          // une prédiction tous les 20 échantillons à 100 Hz = 200 ms
const int LISSAGE = 3;                  // moyenne des 3 dernières prédictions affichées

unsigned long prochaine = 0;
int16_t ax, ay, az, gx, gy, gz;
float biaisX = 0, biaisY = 0, biaisZ = 0;

// tampon 100 Hz partagé entre les deux cœurs
float anneau[CNN_WINDOW][6];
volatile int ecriture = 0;      // prochaine case à écrire
volatile long total100 = 0;     // nb d'échantillons 100 Hz depuis le démarrage
portMUX_TYPE verrou = portMUX_INITIALIZER_UNLOCKED;
TaskHandle_t tacheCnn = nullptr;

float somme3[6] = {0};
int n3 = 0;

int16_t lire16() {
  byte haut = Wire.read();
  byte bas = Wire.read();
  return (haut << 8) | bas;
}

void lireCapteur() {
  Wire.beginTransmission(IMU);
  Wire.write(0x3B);
  Wire.endTransmission(false);
  Wire.requestFrom(IMU, 14);
  ax = lire16();
  ay = lire16();
  az = lire16();
  lire16();  // température
  gx = lire16();
  gy = lire16();
  gz = lire16();
}

void calibrer() {
  long sx = 0, sy = 0, sz = 0;
  for (int i = 0; i < 500; i++) {
    lireCapteur();
    sx += gx;
    sy += gy;
    sz += gz;
    delay(2);
  }
  biaisX = sx / 500.0;
  biaisY = sy / 500.0;
  biaisZ = sz / 500.0;
}

void autoTest() {
  static float w[CNN_WINDOW][6];
  float p[CNN_CLASSES];
  memcpy(w, SELFTEST_WINDOW, sizeof(w));
  unsigned long t0 = micros();
  cnn_predict(w, p);
  unsigned long dt = micros() - t0;
  float ecart = 0;
  for (int k = 0; k < CNN_CLASSES; k++) ecart = fmaxf(ecart, fabsf(p[k] - SELFTEST_PROBS[k]));
  Serial.printf("Auto-test CNN : %s (ecart max %.1e, %s attendu), inference en %lu ms\n",
                ecart < 1e-3f ? "OK" : "ECHEC", ecart, CNN_LABELS[SELFTEST_LABEL], dt / 1000);
}

// Cœur 0 : classe les 2 dernières secondes à chaque réveil
void boucleCnn(void *) {
  static float w[CNN_WINDOW][6];
  float p[CNN_CLASSES], hist[LISSAGE][CNN_CLASSES];
  int nh = 0;
  for (;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    if (total100 < CNN_WINDOW) continue;
    portENTER_CRITICAL(&verrou);
    int debut = ecriture;  // la case la plus ancienne
    for (int i = 0; i < CNN_WINDOW; i++) memcpy(w[i], anneau[(debut + i) % CNN_WINDOW], sizeof(w[i]));
    portEXIT_CRITICAL(&verrou);

    cnn_predict(w, p);
    memcpy(hist[nh % LISSAGE], p, sizeof(p));
    nh++;
    int n = nh < LISSAGE ? nh : LISSAGE, best = 0;
    float moy[CNN_CLASSES];
    for (int k = 0; k < CNN_CLASSES; k++) {
      moy[k] = 0;
      for (int j = 0; j < n; j++) moy[k] += hist[j][k] / n;
      if (moy[k] > moy[best]) best = k;
    }
    Serial.printf("pred:%s,conf:%.2f\n", CNN_LABELS[best], moy[best]);
    vTaskDelay(1);  // laisse tourner la tâche IDLE du cœur 0, même si une inférence dépassait 200 ms (watchdog)
  }
}

// Si l'ESP32 redémarre au milieu d'une lecture, le MPU6050 peut garder SDA à 0 et toutes les lectures
// échouent (valeurs à -0.00). Quelques coups d'horloge sur SCL lui font terminer son octet et libérer le bus.
void debloquerI2C() {
  pinMode(21, INPUT_PULLUP);
  pinMode(22, OUTPUT_OPEN_DRAIN);
  for (int i = 0; i < 9 && digitalRead(21) == LOW; i++) {
    digitalWrite(22, LOW);
    delayMicroseconds(5);
    digitalWrite(22, HIGH);
    delayMicroseconds(5);
  }
}

void setup() {
  Serial.begin(921600);
  delay(1000);
  debloquerI2C();
  Wire.begin(21, 22);
  Wire.setClock(400000);

  Wire.beginTransmission(IMU);  // remise à zéro complète du capteur
  Wire.write(0x6B);
  Wire.write(0x80);
  Wire.endTransmission();
  delay(100);
  Wire.beginTransmission(IMU);  // réveil du capteur
  Wire.write(0x6B);
  Wire.write(0);
  if (Wire.endTransmission() != 0) Serial.println("ERREUR : le MPU6050 ne repond pas, verifie les fils (SDA 21, SCL 22, 3V3, GND)");
  Wire.beginTransmission(IMU);  // filtre passe-bas ~95 Hz
  Wire.write(0x1A);
  Wire.write(2);
  Wire.endTransmission();
  delay(100);

  autoTest();
  Serial.println("Calibration en cours, ne bouge pas le capteur");
  calibrer();
  Serial.println("Calibration terminee");

  xTaskCreatePinnedToCore(boucleCnn, "cnn", 8192, nullptr, 1, &tacheCnn, 0);
  prochaine = micros();
}

void loop() {
  while ((long)(micros() - prochaine) < 0) {}
  prochaine += PERIODE_US;
  if ((long)(micros() - prochaine) > (long)PERIODE_US) prochaine = micros();

  lireCapteur();
  float v[6] = {ax / 16384.0f, ay / 16384.0f, az / 16384.0f,
                (gx - biaisX) / 131.0f, (gy - biaisY) / 131.0f, (gz - biaisZ) / 131.0f};
  Serial.printf("ax:%.2f,ay:%.2f,az:%.2f,gx:%.2f,gy:%.2f,gz:%.2f\n", v[0], v[1], v[2], v[3], v[4], v[5]);

  // 300 Hz -> 100 Hz : moyenne de 3 mesures
  for (int c = 0; c < 6; c++) somme3[c] += v[c];
  if (++n3 == 3) {
    portENTER_CRITICAL(&verrou);
    for (int c = 0; c < 6; c++) anneau[ecriture][c] = somme3[c] / 3.0f;
    ecriture = (ecriture + 1) % CNN_WINDOW;
    total100++;
    portEXIT_CRITICAL(&verrou);
    for (int c = 0; c < 6; c++) somme3[c] = 0;
    n3 = 0;
    if (total100 % PAS_PREDICTION == 0 && tacheCnn) xTaskNotifyGive(tacheCnn);
  }
}
