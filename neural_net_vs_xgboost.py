"""Does a neural network beat XGBoost on this tabular credit data? (TensorFlow/Keras vs. XGBoost)"""
import json, os
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42
COST_FN, COST_FP = 5, 1


def prepare(path="UCI_Credit_Card.csv"):
    df = pd.read_csv(path)
    df = df.rename(columns={"default.payment.next.month": "default", "PAY_0": "PAY_1"}).drop(columns=["ID"])
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    bill = [f"BILL_AMT{i}" for i in range(1, 7)]
    paid = [f"PAY_AMT{i}" for i in range(1, 7)]
    status = [f"PAY_{i}" for i in range(1, 7)]
    lim = df["LIMIT_BAL"].replace(0, np.nan)
    df["utilization_latest"] = df["BILL_AMT1"] / lim
    df["utilization_avg_6m"] = df[bill].mean(axis=1) / lim
    df["pay_ratio_avg_6m"] = (df[paid].sum(axis=1) / df[bill].clip(lower=1).sum(axis=1)).clip(upper=5)
    df["months_delinquent"] = (df[status] > 0).sum(axis=1)
    df["max_delinquency"] = df[status].max(axis=1)
    df["bill_trend"] = df["BILL_AMT1"] - df["BILL_AMT6"]
    df = df.fillna(0)
    return df.drop(columns=["default"]), df["default"]


def split(X, y):
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=RANDOM_STATE)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def fit_xgboost(X_tr, y_tr, X_va, y_va):
    m = XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                      eval_metric="aucpr", early_stopping_rounds=100, random_state=RANDOM_STATE)
    m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return lambda X: m.predict_proba(X)[:, 1]


def fit_neural_net(X_tr, y_tr, X_va, y_va, epochs=200):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    scaler = StandardScaler().fit(X_tr)
    tx = scaler.transform
    Xtr, Xva = tx(X_tr), tx(X_va)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(Xtr.shape[1],)),
        tf.keras.layers.Dense(64, activation="relu"), tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation="relu"), tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(name="auc")])
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=15, restore_best_weights=True)
    hist = model.fit(Xtr, np.asarray(y_tr), validation_data=(Xva, np.asarray(y_va)), epochs=epochs,
                     batch_size=256, callbacks=[stop], verbose=0)
    predict = lambda X: model.predict(tx(X), verbose=0).ravel()
    predict.epochs = len(hist.history["loss"])
    return predict


def cost_cutoff(p_va, y_va):
    grid = np.arange(0.02, 0.9, 0.01)
    costs = [COST_FN * ((p_va < t) & (y_va == 1)).sum() + COST_FP * ((p_va >= t) & (y_va == 0)).sum() for t in grid]
    return float(grid[int(np.argmin(costs))])


def evaluate(name, predict, X_va, y_va, X_te, y_te):
    p_va, p_te = predict(X_va), predict(X_te)
    t = cost_cutoff(p_va, np.asarray(y_va))
    y = np.asarray(y_te)
    caught = int(((p_te >= t) & (y == 1)).sum())
    fa = int(((p_te >= t) & (y == 0)).sum())
    return {"model": name, "test_roc_auc": round(roc_auc_score(y, p_te), 4),
            "test_pr_auc": round(average_precision_score(y, p_te), 4), "cost_cutoff": round(t, 2),
            "defaulters_caught": caught, "defaulters_total": int(y.sum()), "false_alarms": fa,
            "total_cost": COST_FN * int(y.sum() - caught) + COST_FP * fa}


if __name__ == "__main__":
    X, y = prepare()
    X_tr, X_va, X_te, y_tr, y_va, y_te = split(X, y)
    xgb = fit_xgboost(X_tr, y_tr, X_va, y_va)
    nn = fit_neural_net(X_tr, y_tr, X_va, y_va)
    res = [evaluate("XGBoost", xgb, X_va, y_va, X_te, y_te),
           evaluate("Neural network (TensorFlow/Keras)", nn, X_va, y_va, X_te, y_te)]
    res[1]["epochs_trained"] = nn.epochs
    os.makedirs("outputs", exist_ok=True)
    json.dump(res, open("outputs/neural_net_vs_xgboost.json", "w"), indent=2)
    print(pd.DataFrame(res).to_string(index=False))
