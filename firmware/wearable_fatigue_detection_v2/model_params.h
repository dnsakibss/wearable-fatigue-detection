// Placeholder model. ml/train_loso.py overwrites this file with trained values.
// While MODEL_READY is 0 the device logs features but never raises an alert.
// Feature order: f_hr_rel, f_ln_rmssd, f_ln_sdnn, f_act, f_act_std, f_gyro, f_temp_d
#pragma once

#define MODEL_READY 0
#define N_FEATURES 7

static const float FEAT_MEAN[N_FEATURES]  = {0, 0, 0, 0, 0, 0, 0};
static const float FEAT_SCALE[N_FEATURES] = {1, 1, 1, 1, 1, 1, 1};
static const float MODEL_COEF[N_FEATURES] = {0, 0, 0, 0, 0, 0, 0};
static const float MODEL_INTERCEPT = 0.0f;
static const float MODEL_THRESHOLD = 0.5f;