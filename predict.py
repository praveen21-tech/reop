# predict_final.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import xgboost as xgb
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Conv1D, MaxPooling1D
from tensorflow.keras.callbacks import EarlyStopping


train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
interactions = pd.read_csv("data/interactions.csv")


interactions_filtered = interactions.loc[interactions['days_before_service'] >= 15].copy()
interactions_filtered.loc[:, 'cumulative_commitments'] = interactions_filtered['cumulative_commitments'].fillna(0)
interactions_filtered.loc[:, 'cumulative_interest_signals'] = interactions_filtered['cumulative_interest_signals'].fillna(0)
interactions_filtered.loc[:, 'interaction_date'] = pd.to_datetime(interactions_filtered['interaction_date'], dayfirst=True)


route_mean = train.groupby(['origin_hub_id','destination_hub_id'])['final_service_units'].mean().reset_index()
route_mean.rename(columns={'final_service_units':'route_mean_units'}, inplace=True)

train = train.merge(route_mean, on=['origin_hub_id','destination_hub_id'], how='left')
test = test.merge(route_mean, on=['origin_hub_id','destination_hub_id'], how='left')
train['route_mean_units'] = train['route_mean_units'].fillna(train['final_service_units'].mean())
test['route_mean_units'] = test['route_mean_units'].fillna(train['final_service_units'].mean())

cat_cols = ['origin_hub_id','destination_hub_id','origin_region','destination_region','origin_hub_tier','destination_hub_tier']
for col in cat_cols:
    if col in train.columns:
        le = LabelEncoder()
        le.fit(pd.concat([train[col], test[col]]))
        train[col] = le.transform(train[col])
        test[col] = le.transform(test[col])
    else:
        train[col] = 0
        test[col] = 0


for df in [train, test]:
    df['service_date'] = pd.to_datetime(df['service_date'], dayfirst=True)
    df['month'] = df['service_date'].dt.month
    df['day'] = df['service_date'].dt.day
    df['weekday'] = df['service_date'].dt.weekday
    df['week_of_year'] = df['service_date'].dt.isocalendar().week


seq_features = interactions_filtered.pivot_table(
    index=['service_date','origin_hub_id','destination_hub_id'],
    columns='days_before_service',
    values=['cumulative_commitments','cumulative_interest_signals'],
    fill_value=0
)


seq_features.columns = [f'{i}_{j}' for i,j in seq_features.columns]
seq_features = seq_features.reset_index()
seq_features['service_date'] = pd.to_datetime(seq_features['service_date'], dayfirst=True)

# Merge sequence features
train = train.merge(seq_features, on=['service_date','origin_hub_id','destination_hub_id'], how='left')
test = test.merge(seq_features, on=['service_date','origin_hub_id','destination_hub_id'], how='left')
train.fillna(0, inplace=True)
test.fillna(0, inplace=True)


tab_features = [
    'origin_hub_id','destination_hub_id',
    'origin_region','destination_region','origin_hub_tier','destination_hub_tier',
    'month','day','weekday','week_of_year',
    'route_mean_units'
]

X_tab = train[tab_features]
X_tab_test = test[tab_features]
y = train['final_service_units']

# Split into train/val
X_tab_train, X_tab_val, y_train, y_val = train_test_split(X_tab, y, test_size=0.2, random_state=42)

dtrain = xgb.DMatrix(X_tab_train, label=y_train)
dval = xgb.DMatrix(X_tab_val, label=y_val)
dtest = xgb.DMatrix(X_tab_test)

params = {
    'objective': 'reg:squarederror',
    'learning_rate': 0.05,
    'max_depth': 7,
    'subsample': 0.85,
    'colsample_bytree': 0.85,
    'nthread': -1,
    'seed': 42
}

evals = [(dtrain,'train'), (dval,'eval')]

model_xgb = xgb.train(
    params,
    dtrain,
    num_boost_round=2000,
    evals=evals,
    early_stopping_rounds=50,
    verbose_eval=50
)

pred_xgb_val = model_xgb.predict(dval)
pred_xgb_test = model_xgb.predict(dtest)


seq_cols = [c for c in train.columns if '_' in c and ('cumulative_commitments' in c or 'cumulative_interest_signals' in c)]
X_seq = train[seq_cols].values.reshape(len(train), -1, 1)
X_seq_test = test[seq_cols].values.reshape(len(test), -1, 1)

# Train/val split for sequences
X_seq_train, X_seq_val = train_test_split(X_seq, test_size=0.2, random_state=42)


seq_len = X_seq_train.shape[1]
lstm_model = Sequential()
lstm_model.add(Conv1D(32, kernel_size=3, activation='relu', input_shape=(seq_len,1)))
lstm_model.add(MaxPooling1D(2))
lstm_model.add(LSTM(64, activation='tanh', return_sequences=False))
lstm_model.add(Dropout(0.2))
lstm_model.add(Dense(32, activation='relu'))
lstm_model.add(Dense(1, activation='linear'))
lstm_model.compile(optimizer='adam', loss='mse')

early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
lstm_model.fit(X_seq_train, y_train.values, validation_split=0.2, epochs=10, batch_size=32, callbacks=[early_stop], verbose=1)

pred_lstm_val = lstm_model.predict(X_seq_val).flatten()
pred_lstm_test = lstm_model.predict(X_seq_test).flatten()



pred_val_ensemble = 0.6*pred_xgb_val + 0.4*pred_lstm_val
pred_test_ensemble = 0.6*pred_xgb_test + 0.4*pred_lstm_test

pred_val_ensemble = np.clip(pred_val_ensemble,0,None)
pred_test_ensemble = np.clip(pred_test_ensemble,0,None)

rmse = np.sqrt(mean_squared_error(y_val, pred_val_ensemble))
print(f"Validation RMSE (Ensemble): {rmse:.2f}")

# =======================
# 12. Save submission
# =======================
test['final_service_units'] = pred_test_ensemble
submission = test[['service_key','final_service_units']]
submission.to_csv("submission.csv", index=False)
print("Submission file saved successfully!")
