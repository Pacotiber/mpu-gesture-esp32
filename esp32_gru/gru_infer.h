// Inférence du GRU quantifié, en C pur (même code sur l'ESP32 et sur le PC pour le vérifier).
//
// Entrée : une fenêtre de GRU_WINDOW échantillons à 100 Hz, 6 axes (ax, ay, az en g ; gx, gy, gz en °/s),
// du plus ancien au plus récent. Étapes, identiques à l'entraînement (make_repo_dataset.py + nets.py) :
//   1. z-score par axe calculé sur la fenêtre elle-même (axe constant -> 0)
//   2. moyenne par paquets de GRU_POOL échantillons (200 -> 66 pas)
//   3. GRU (portes r, z, n comme PyTorch), état caché GRU_HIDDEN
//   4. couche linéaire sur le dernier état caché -> GRU_CLASSES logits, puis softmax
//
// Quantification : poids en int8, une échelle float par ligne (w = q * échelle) ; biais et calculs en float.
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "gru_model.h"

#define GRU_STEPS (GRU_WINDOW / GRU_POOL)

static float gru_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// y[r] = échelle[r] * sum_c q[r][c] * x[c] + b[r]
static void gru_matvec(const int8_t *q, const float *scale, const float *b, const float *x, int rows, int cols, float *y) {
  for (int r = 0; r < rows; r++) {
    const int8_t *w = q + r * cols;
    float s = 0.0f;
    for (int c = 0; c < cols; c++) s += (float)w[c] * x[c];
    y[r] = s * scale[r] + (b ? b[r] : 0.0f);
  }
}

// window : GRU_WINDOW x 6 valeurs (modifiée sur place : z-score). probs : GRU_CLASSES probabilités.
static void gru_predict(float window[][6], float *probs) {
  // 1. z-score par axe
  for (int c = 0; c < 6; c++) {
    float m = 0.0f, v = 0.0f;
    for (int i = 0; i < GRU_WINDOW; i++) m += window[i][c];
    m /= GRU_WINDOW;
    for (int i = 0; i < GRU_WINDOW; i++) {
      float d = window[i][c] - m;
      v += d * d;
    }
    float sd = sqrtf(v / GRU_WINDOW);
    for (int i = 0; i < GRU_WINDOW; i++) window[i][c] = sd > 1e-6f ? (window[i][c] - m) / sd : 0.0f;
  }

  static float h[GRU_HIDDEN], gi[3 * GRU_HIDDEN], gh[3 * GRU_HIDDEN];
  memset(h, 0, sizeof(h));
  for (int t = 0; t < GRU_STEPS; t++) {
    // 2. moyenne de GRU_POOL échantillons
    float x[6];
    for (int c = 0; c < 6; c++) {
      float s = 0.0f;
      for (int k = 0; k < GRU_POOL; k++) s += window[t * GRU_POOL + k][c];
      x[c] = s / GRU_POOL;
    }
    // 3. GRU : lignes 0..H-1 = r, H..2H-1 = z, 2H..3H-1 = n
    gru_matvec(GRU_W_IH, GRU_S_IH, GRU_B_IH, x, 3 * GRU_HIDDEN, 6, gi);
    gru_matvec(GRU_W_HH, GRU_S_HH, GRU_B_HH, h, 3 * GRU_HIDDEN, GRU_HIDDEN, gh);
    for (int j = 0; j < GRU_HIDDEN; j++) {
      float r = gru_sigmoid(gi[j] + gh[j]);
      float z = gru_sigmoid(gi[GRU_HIDDEN + j] + gh[GRU_HIDDEN + j]);
      float n = tanhf(gi[2 * GRU_HIDDEN + j] + r * gh[2 * GRU_HIDDEN + j]);
      h[j] = (1.0f - z) * n + z * h[j];
    }
  }
  // 4. classifieur + softmax
  float logits[GRU_CLASSES];
  gru_matvec(GRU_W_FC, GRU_S_FC, GRU_B_FC, h, GRU_CLASSES, GRU_HIDDEN, logits);
  float mx = logits[0], sum = 0.0f;
  for (int k = 1; k < GRU_CLASSES; k++) if (logits[k] > mx) mx = logits[k];
  for (int k = 0; k < GRU_CLASSES; k++) sum += (probs[k] = expf(logits[k] - mx));
  for (int k = 0; k < GRU_CLASSES; k++) probs[k] /= sum;
}
