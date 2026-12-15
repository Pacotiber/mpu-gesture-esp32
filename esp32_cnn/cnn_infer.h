// Inférence du CNN 1D quantifié, en C pur (même code sur l'ESP32 et sur le PC pour le vérifier).
//
// Entrée : une fenêtre de CNN_WINDOW échantillons à 100 Hz, 6 axes (ax, ay, az en g ; gx, gy, gz en °/s),
// du plus ancien au plus récent. Étapes, identiques à l'entraînement (make_repo_dataset.py + nets.py) :
//   1. z-score par axe calculé sur la fenêtre elle-même (axe constant -> 0)
//   2. convolutions dans le temps (rembourrage de zéros, même longueur), ReLU,
//      max-pooling par 2 après chaque convolution sauf la dernière
//   3. moyenne de chaque filtre sur le temps
//   4. couche linéaire -> CNN_CLASSES logits, puis softmax
//
// Quantification : poids en int8, une échelle float par filtre (w = q * échelle) ; biais et calculs en float.
#pragma once
#pragma GCC optimize("O3")  // Arduino compile en -Os : les boucles de convolution vont environ 2x plus vite en O3
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "cnn_model.h"

// x : in canaux x len pas ; y : out canaux x len pas (ReLU appliquée)
// Chaque poids est converti en float une seule fois (q * échelle), puis appliqué à toute la ligne
// de temps : la boucle intérieure est contiguë et sans test de bord (le rembourrage de zéros
// revient à ne pas sommer hors de la fenêtre).
static void cnn_conv(const CnnLayer *L, const float *x, int len, float *y) {
  int pad = L->k / 2;
  for (int o = 0; o < L->out; o++) {
    const int8_t *w = L->w + o * L->in * L->k;
    const float sc = L->s[o];
    float *yo = y + o * len;
    for (int t = 0; t < len; t++) yo[t] = 0.0f;
    for (int i = 0; i < L->in; i++) {
      const float *xi = x + i * len;
      const int8_t *wi = w + i * L->k;
      for (int j = 0; j < L->k; j++) {
        const float wj = (float)wi[j] * sc;
        const int off = j - pad;
        const int t0 = off < 0 ? -off : 0, t1 = off > 0 ? len - off : len;
        const float *xs = xi + off;
        for (int t = t0; t < t1; t++) yo[t] += wj * xs[t];
      }
    }
    const float bo = L->b[o];
    for (int t = 0; t < len; t++) {
      float s = yo[t] + bo;
      yo[t] = s > 0.0f ? s : 0.0f;
    }
  }
}

// window : CNN_WINDOW x 6 valeurs (modifiée sur place : z-score). probs : CNN_CLASSES probabilités.
static void cnn_predict(float window[][6], float *probs) {
  static float a[CNN_BUF], b[CNN_BUF];
  // 1. z-score par axe, rangé canal par canal dans a
  for (int c = 0; c < 6; c++) {
    float m = 0.0f, v = 0.0f;
    for (int i = 0; i < CNN_WINDOW; i++) m += window[i][c];
    m /= CNN_WINDOW;
    for (int i = 0; i < CNN_WINDOW; i++) {
      float d = window[i][c] - m;
      v += d * d;
    }
    float sd = sqrtf(v / CNN_WINDOW);
    for (int i = 0; i < CNN_WINDOW; i++) a[c * CNN_WINDOW + i] = sd > 1e-6f ? (window[i][c] - m) / sd : 0.0f;
  }
  // 2. convolutions (a -> b), puis max-pooling (b -> a)
  int len = CNN_WINDOW;
  for (int l = 0; l < CNN_N_LAYERS; l++) {
    const CnnLayer *L = &CNN_LAYERS[l];
    cnn_conv(L, a, len, b);
    if (l < CNN_N_LAYERS - 1) {
      int half = len / 2;
      for (int o = 0; o < L->out; o++)
        for (int t = 0; t < half; t++) a[o * half + t] = fmaxf(b[o * len + 2 * t], b[o * len + 2 * t + 1]);
      len = half;
    }
  }
  // 3. moyenne sur le temps (la sortie de la dernière convolution est dans b)
  float f[CNN_FEATURES];
  for (int o = 0; o < CNN_FEATURES; o++) {
    float s = 0.0f;
    for (int t = 0; t < len; t++) s += b[o * len + t];
    f[o] = s / len;
  }
  // 4. classifieur + softmax
  float logits[CNN_CLASSES];
  for (int k = 0; k < CNN_CLASSES; k++) {
    const int8_t *w = CNN_W_FC + k * CNN_FEATURES;
    float s = 0.0f;
    for (int o = 0; o < CNN_FEATURES; o++) s += (float)w[o] * f[o];
    logits[k] = s * CNN_S_FC[k] + CNN_B_FC[k];
  }
  float mx = logits[0], sum = 0.0f;
  for (int k = 1; k < CNN_CLASSES; k++) if (logits[k] > mx) mx = logits[k];
  for (int k = 0; k < CNN_CLASSES; k++) sum += (probs[k] = expf(logits[k] - mx));
  for (int k = 0; k < CNN_CLASSES; k++) probs[k] /= sum;
}
