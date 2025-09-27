import pandas as pd
import requests
from bs4 import BeautifulSoup
from xgboost import XGBClassifier
from sklearn.preprocessing import OneHotEncoder
import streamlit as st
import numpy as np
import os

# 過去レースデータ読み込み
if os.path.exists("race_data_full.csv"):
    past_data = pd.read_csv("race_data_full.csv")
else:
    st.write("過去データCSV（race_data_full.csv）を用意してください。")

# 統計的特徴量追加
def add_stat_features(df, past_data):
    df["馬勝率"] = df["馬名"].map(past_data.groupby("馬名")["着順"].apply(lambda x: (x==1).mean()))
    df["騎手勝率"] = df["騎手"].map(past_data.groupby("騎手")["着順"].apply(lambda x: (x==1).mean()))
    df["調教師勝率"] = df["調教師"].map(past_data.groupby("調教師")["着順"].apply(lambda x: (x==1).mean()))
    df["馬場適性"] = df.apply(lambda row: (past_data[(past_data["馬名"]==row["馬名"]) & (past_data["馬場"]==row["馬場"])]["着順"]==1).mean(), axis=1)
    df["距離適性"] = df.apply(lambda row: (past_data[(past_data["馬名"]==row["馬名"]) & (past_data["距離"]==row["距離"])]["着順"]==1).mean(), axis=1)
    df.fillna(0.0, inplace=True)
    return df

# データ前処理
def preprocess_data(df, enc=None):
    cat_cols = ["馬名","騎手","調教師","父","母","馬場","性別"]
    if enc is None:
        enc = OneHotEncoder(sparse=False, handle_unknown='ignore')
        X_cat = enc.fit_transform(df[cat_cols])
    else:
        X_cat = enc.transform(df[cat_cols])
    X_num = df[["斤量","人気","距離","馬齢","馬勝率","騎手勝率","調教師勝率","馬場適性","距離適性"]].values
    X = np.hstack([X_num, X_cat])
    y = (df["着順"]==1).astype(int)
    return X, y, enc

# モデル学習
def train_model(X, y):
    model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    model.fit(X, y)
    return model

# 予想
def predict_race(model, enc, df_new, past_data):
    df_new = add_stat_features(df_new, past_data)
    X_new, _, _ = preprocess_data(df_new, enc)
    df_new["勝率予測"] = model.predict_proba(X_new)[:,1]
    return df_new.sort_values("勝率予測", ascending=False)

# レースデータ取得
def fetch_race_data(race_url):
    res = requests.get(race_url)
    soup = BeautifulSoup(res.content, "lxml")
    horses = []
    try:
        distance = int(soup.select_one("div.race_data span.distance").text.replace("m",""))
        condition = soup.select_one("div.race_data span.condition").text
    except:
        distance = 0
        condition = "不明"
    rows = soup.select("table.race_table_01 tr")[1:]
    for row in rows:
        cols = row.find_all("td")
        if len(cols)<15:
            continue
        horse = {
            "馬名": cols[3].text.strip(),
            "騎手": cols[5].text.strip(),
            "調教師": cols[8].text.strip(),
            "斤量": float(cols[6].text.strip()),
            "人気": int(cols[7].text.strip()),
            "着順": int(cols[0].text.strip().replace("中止","0").replace("取消","0")),
            "距離": distance,
            "馬場": condition,
            "父": cols[9].text.strip(),
            "母": cols[10].text.strip(),
            "馬齢": int(cols[2].text.strip()),
            "性別": cols[1].text.strip()
        }
        horses.append(horse)
    return pd.DataFrame(horses)

st.title("競馬AI勝率予想サイト（プロ仕様）")

race_url = st.text_input("予想したいレースURLを入力")
if race_url:
    st.write("予想中...")
    df_new = fetch_race_data(race_url)
    X, y, enc = preprocess_data(past_data)
    model = train_model(X, y)
    pred_df = predict_race(model, enc, df_new, past_data)
    st.subheader("予想結果（勝率順）")
    st.dataframe(pred_df[["馬名","騎手","調教師","斤量","人気","距離","馬場","父","母","馬齢","性別","勝率予測"]])
streamlit
pandas
numpy
requests
beautifulsoup4
lxml
xgboost
scikit-learn
