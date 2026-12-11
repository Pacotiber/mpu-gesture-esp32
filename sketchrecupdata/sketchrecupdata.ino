#include <Wire.h>

const int IMU = 0x68;
const unsigned long PERIODE_US = 3333;   // 300 mesures par seconde
unsigned long prochaine = 0;

int16_t ax, ay, az, gx, gy, gz;             // mesures brutes
float biaisX = 0, biaisY = 0, biaisZ = 0;   // décalages du gyro

int16_t lire16() {
  byte haut = Wire.read();
  byte bas  = Wire.read();
  return (haut << 8) | bas;
}

// Lit les 6 mesures et les range dans les variables globales
void lireCapteur() {
  Wire.beginTransmission(IMU);
  Wire.write(0x3B);
  Wire.endTransmission(false);
  Wire.requestFrom(IMU, 14);

  ax = lire16();
  ay = lire16();
  az = lire16();
  lire16();          // température, on la saute
  gx = lire16();
  gy = lire16();
  gz = lire16();
}

// Mesure le décalage du gyro, capteur immobile
void calibrer() {
  long sommeX = 0, sommeY = 0, sommeZ = 0;

  for (int i = 0; i < 500; i++) {
    lireCapteur();
    sommeX += gx;
    sommeY += gy;
    sommeZ += gz;
    delay(2);
  }

  biaisX = sommeX / 500.0;
  biaisY = sommeY / 500.0;
  biaisZ = sommeZ / 500.0;
}

void setup() {
  Serial.begin(921600);   // 115200 bauds ne passent qu'environ 200 lignes/s
  delay(1000);
  Wire.begin(21, 22);
  Wire.setClock(400000);  // I2C rapide : lecture des 14 octets en ~0,5 ms au lieu de ~1,5 ms

  // Réveil du capteur
  Wire.beginTransmission(IMU);
  Wire.write(0x6B);
  Wire.write(0);
  Wire.endTransmission();

  // Filtre passe-bas du capteur à ~95 Hz (registre CONFIG), sous la moitié de 300 Hz
  Wire.beginTransmission(IMU);
  Wire.write(0x1A);
  Wire.write(2);
  Wire.endTransmission();
  delay(100);

  Serial.println("Calibration en cours, ne bouge pas le capteur");
  calibrer();
  Serial.println("Calibration terminee");
  prochaine = micros();
}

void loop() {
  // Attend la prochaine échéance : une mesure toutes les 3333 µs, sans dérive
  while ((long)(micros() - prochaine) < 0) {}
  prochaine += PERIODE_US;
  if ((long)(micros() - prochaine) > (long)PERIODE_US) prochaine = micros();  // trop de retard : on repart

  lireCapteur();

  // Accéléro en g
  float axG = ax / 16384.0;
  float ayG = ay / 16384.0;
  float azG = az / 16384.0;

  // Gyro en °/s, décalage retiré
  float gxDps = (gx - biaisX) / 131.0;
  float gyDps = (gy - biaisY) / 131.0;
  float gzDps = (gz - biaisZ) / 131.0;

  // Format "nom:valeur" lisible par le Moniteur ET le Traceur
  Serial.printf("ax:%.2f,ay:%.2f,az:%.2f,gx:%.2f,gy:%.2f,gz:%.2f\n",
                axG, ayG, azG, gxDps, gyDps, gzDps);
}