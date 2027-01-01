"""Prédiction de résiliation d'une carte de crédit.

Application Streamlit : un modèle (forêt aléatoire) estime si un client
risque de résilier sa carte, à partir de sept indicateurs d'activité.
Le modèle est entraîné au démarrage sur le jeu de données public
BankChurners (10 127 clients anonymisés), puis gardé en cache.

Lancement local : streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

DATA = Path(__file__).with_name("Dataset.csv")

SHORT = {
    "Total_Trans_Ct": "Nb de transactions",
    "Total_Revolving_Bal": "Solde renouvelable",
    "Total_Trans_Amt": "Montant des transactions",
    "Total_Relationship_Count": "Produits détenus",
    "Total_Ct_Chng_Q4_Q1": "Évol. nb transactions",
    "Total_Amt_Chng_Q4_Q1": "Évol. montant",
    "Customer_Age": "Âge",
}

FEATURES = {
    "Total_Trans_Ct": "Nombre de transactions (12 mois)",
    "Total_Revolving_Bal": "Solde renouvelable",
    "Total_Trans_Amt": "Montant des transactions (12 mois)",
    "Total_Relationship_Count": "Nombre de produits détenus",
    "Total_Ct_Chng_Q4_Q1": "Évolution du nombre de transactions (T4 / T1)",
    "Total_Amt_Chng_Q4_Q1": "Évolution du montant des transactions (T4 / T1)",
    "Customer_Age": "Âge du client",
}

st.set_page_config(page_title="Résiliation de carte de crédit", page_icon="💳", layout="wide")


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA, sep=";")
    df["Résilié"] = (df["Attrition_Flag"] == "Attrited Customer").astype(int)
    return df


@st.cache_resource
def train(df: pd.DataFrame):
    X, y = df[list(FEATURES)], df["Résilié"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    model = RandomForestClassifier(
        n_estimators=150, max_depth=12, min_samples_leaf=2,
        class_weight="balanced", random_state=42, n_jobs=1,
    )
    model.fit(X_train, y_train)
    y_hat = model.predict(X_test)
    scores = {
        "exactitude": accuracy_score(y_test, y_hat),
        "rappel": recall_score(y_test, y_hat),
        "précision": precision_score(y_test, y_hat),
        "test": len(y_test),
    }
    return model, scores


def pct(x: float) -> str:
    return f"{x * 100:.1f} %".replace(".", ",")


def num(n: int) -> str:
    return f"{n:,}".replace(",", "\u202f")


df = load_data()
with st.spinner("Entraînement du modèle…"):
    model, scores = train(df)

st.title("💳 Résiliation de carte de crédit")
st.caption("Prédire quels clients risquent de quitter le service, pour leur proposer une offre avant leur départ.")

page = st.sidebar.radio("Navigation", ("Présentation", "Simuler un client", "Analyser un lot de clients"))
st.sidebar.markdown("---")
st.sidebar.caption("Projet data science · Afolabi Abubacar")
st.sidebar.markdown("[Code source](https://github.com/King-Afolabi/bank_card) · [Portfolio](https://king-afolabi.github.io/Portfolio/)")

if page == "Présentation":
    taux = df["Résilié"].mean()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clients dans le jeu de données", num(len(df)))
    c2.metric("Taux de résiliation observé", pct(taux))
    c3.metric("Exactitude sur le jeu de test", pct(scores["exactitude"]))
    c4.metric("Résiliations détectées (rappel)", pct(scores["rappel"]))
    st.markdown(
        f"""
### La démarche
- **Données** : jeu de données public *BankChurners* ({num(len(df))} clients anonymisés), dont {pct(taux)} ont résilié leur carte.
- **Variables** : sept indicateurs d'activité, choisis pour leur lien avec la résiliation.
- **Modèle** : forêt aléatoire de 150 arbres, classes rééquilibrées (les résiliations sont minoritaires).
- **Évaluation** : 25 % des clients mis de côté ({num(scores['test'])} clients), jamais vus à l'entraînement.
  Précision sur les résiliations : {pct(scores['précision'])}.
"""
    )
    st.subheader("Poids de chaque variable dans la décision")
    imp = pd.DataFrame({"Variable": [SHORT[f] for f in FEATURES], "Importance": model.feature_importances_})
    st.bar_chart(imp, x="Variable", y="Importance", horizontal=True, sort="-Importance", x_label="Importance", y_label="")
    st.caption("Le modèle est entraîné dans votre navigateur au chargement de la page ; aucune donnée n'est envoyée à un serveur.")

elif page == "Simuler un client":
    st.subheader("Ajustez le profil du client")
    left, right = st.columns([3, 2], gap="large")
    with left:
        a, b = st.columns(2)
        values = {
            "Total_Trans_Ct": a.slider(FEATURES["Total_Trans_Ct"], 10, 139, 45),
            "Total_Revolving_Bal": b.slider(FEATURES["Total_Revolving_Bal"], 0, 2517, 600),
            "Total_Trans_Amt": a.slider(FEATURES["Total_Trans_Amt"], 510, 18484, 2500),
            "Total_Relationship_Count": b.slider(FEATURES["Total_Relationship_Count"], 1, 6, 3),
            "Total_Ct_Chng_Q4_Q1": a.slider(FEATURES["Total_Ct_Chng_Q4_Q1"], 0.0, 3.7, 0.6, 0.01),
            "Total_Amt_Chng_Q4_Q1": b.slider(FEATURES["Total_Amt_Chng_Q4_Q1"], 0.0, 3.4, 0.7, 0.01),
            "Customer_Age": a.slider(FEATURES["Customer_Age"], 26, 73, 45),
        }
    client = pd.DataFrame([values])
    proba = float(model.predict_proba(client)[0, 1])
    with right:
        st.metric("Probabilité de résiliation", pct(proba))
        st.progress(min(max(proba, 0.0), 1.0))
        if proba >= 0.5:
            st.warning("Client à risque : lui proposer une offre de fidélisation.", icon="⚠️")
        else:
            st.success("Client stable : aucun signal de départ.", icon="✅")
        st.caption("Astuce : peu de transactions et une activité en baisse entre le 1er et le 4e trimestre font monter le risque.")

else:
    st.subheader("Prédictions sur un échantillon de clients réels")
    c1, c2 = st.columns(2)
    n = c1.slider("Nombre de clients", 5, 200, 20)
    seed = c2.number_input("Tirage (graine aléatoire)", 0, 9999, 0)
    sample = df.sample(n=n, random_state=int(seed))
    pred = model.predict(sample[list(FEATURES)])
    out = sample[list(FEATURES)].rename(columns=FEATURES)
    out["Réalité"] = sample["Résilié"].map({0: "Reste", 1: "A résilié"}).values
    out["Prédiction"] = pd.Series(pred, index=sample.index).map({0: "Reste", 1: "Va résilier"}).values
    juste = (pred == sample["Résilié"].values).mean()
    st.metric("Prédictions justes sur cet échantillon", pct(juste))
    st.dataframe(out, width="stretch", hide_index=True)
    st.caption("Ces clients font partie du jeu de données : certains ont servi à l'entraînement, le score réel est celui du jeu de test (page Présentation).")
