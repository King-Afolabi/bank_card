"""Prédiction de résiliation d'une carte de crédit.

Application Streamlit : un modèle (forêt aléatoire) estime si un client
risque de résilier sa carte, à partir de sept indicateurs d'activité.
Le modèle est entraîné au démarrage sur le jeu de données public
BankChurners (10 127 clients anonymisés), puis gardé en cache.

Lancement local : streamlit run app.py
"""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split

DATA = Path(__file__).with_name("Dataset.csv")

# Bleu = le client reste, orange = il résilie (couple lisible par les daltoniens).
BLEU, ORANGE = "#2563eb", "#ea580c"

FEATURES = {
    "Total_Trans_Ct": "Nombre de transactions (12 mois)",
    "Total_Revolving_Bal": "Solde renouvelable",
    "Total_Trans_Amt": "Montant des transactions (12 mois)",
    "Total_Relationship_Count": "Nombre de produits détenus",
    "Total_Ct_Chng_Q4_Q1": "Évolution du nombre de transactions (T4 / T1)",
    "Total_Amt_Chng_Q4_Q1": "Évolution du montant des transactions (T4 / T1)",
    "Customer_Age": "Âge du client",
}
SHORT = {
    "Total_Trans_Ct": "Nb de transactions",
    "Total_Revolving_Bal": "Solde renouvelable",
    "Total_Trans_Amt": "Montant des transactions",
    "Total_Relationship_Count": "Produits détenus",
    "Total_Ct_Chng_Q4_Q1": "Évol. nb transactions",
    "Total_Amt_Chng_Q4_Q1": "Évol. montant",
    "Customer_Age": "Âge",
}
STATUT = {0: "Reste", 1: "A résilié"}

st.set_page_config(page_title="Résiliation de carte de crédit", page_icon="💳", layout="wide")

st.markdown(
    f"""
<style>
  .block-container {{ padding-top: 2rem; max-width: 1180px; }}
  .hero {{
    border-radius: 18px; padding: 28px 32px; margin-bottom: 8px; color: #e8eef7;
    background: radial-gradient(120% 140% at 100% 0%, #1e3a8a 0%, #0b1220 60%);
  }}
  .hero h1 {{ color: #fff; font-size: 2.1rem; margin: 6px 0 8px; padding: 0; }}
  .hero p {{ color: #b6c3d6; margin: 0; max-width: 760px; font-size: 1.02rem; }}
  .hero .tag {{ font: 600 .78rem ui-monospace, SFMono-Regular, Menlo, monospace; color: #7dd3fc; }}
  .hero .chips {{ margin-top: 16px; display: flex; flex-wrap: wrap; gap: 8px; }}
  .hero .chips span {{
    font: 500 .78rem ui-monospace, SFMono-Regular, Menlo, monospace; color: #cbd5e1;
    border: 1px solid rgba(255,255,255,.16); border-radius: 999px; padding: 3px 10px;
  }}
  .kpi {{ border: 1px solid #e2e8f0; border-radius: 14px; padding: 16px 18px; background: #fff; height: 100%; margin-bottom: 8px; }}
  .kpi b {{ display: block; font-size: 1.7rem; color: #0f172a; line-height: 1.2; }}
  .kpi span {{ color: #475569; font-size: .9rem; }}
  .step {{ border: 1px solid #e2e8f0; border-radius: 14px; padding: 16px 18px; background: #f8fafc; height: 100%; margin-bottom: 8px; }}
  .step em {{ font: 600 .75rem ui-monospace, SFMono-Regular, Menlo, monospace; color: {BLEU}; font-style: normal; }}
  .step b {{ display: block; margin: 4px 0 6px; color: #0f172a; }}
  .step p {{ margin: 0; color: #475569; font-size: .92rem; }}
  .verdict {{ border-radius: 16px; padding: 22px 24px; color: #fff; }}
  .verdict b {{ display: block; font-size: 3rem; line-height: 1.1; }}
  .verdict span {{ font-size: 1rem; opacity: .95; }}
  .legend {{ display: flex; gap: 18px; color: #475569; font-size: .9rem; margin: 2px 0 6px; }}
  .legend i {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; }}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA, sep=";")
    df["Résilié"] = (df["Attrition_Flag"] == "Attrited Customer").astype(int)
    df["Statut"] = df["Résilié"].map(STATUT)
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
        "matrice": confusion_matrix(y_test, y_hat),
    }
    return model, scores


def pct(x: float) -> str:
    return f"{x * 100:.1f}\u202f%".replace(".", ",")


def num(n) -> str:
    return f"{int(n):,}".replace(",", "\u202f")


def kpi(col, value: str, label: str) -> None:
    col.markdown(f'<div class="kpi"><b>{value}</b><span>{label}</span></div>', unsafe_allow_html=True)


def legend() -> None:
    st.markdown(
        f'<div class="legend"><span><i style="background:{BLEU}"></i>Reste client</span>'
        f'<span><i style="background:{ORANGE}"></i>A résilié</span></div>',
        unsafe_allow_html=True,
    )


COULEURS = alt.Scale(domain=list(STATUT.values()), range=[BLEU, ORANGE])

df = load_data()
with st.spinner("Entraînement du modèle dans votre navigateur…"):
    model, scores = train(df)
taux = df["Résilié"].mean()

st.markdown(
    f"""
<div class="hero">
  <span class="tag">// projet data science · classification</span>
  <h1>Qui va résilier sa carte de crédit ?</h1>
  <p>Une banque perd des clients sans les voir partir. Ce modèle repère, à partir de leur activité,
  ceux qui risquent de résilier, pour leur proposer une offre avant leur départ.</p>
  <div class="chips"><span>Python</span><span>pandas</span><span>scikit-learn</span><span>forêt aléatoire</span>
  <span>Streamlit</span><span>{num(len(df))} clients</span></div>
</div>
""",
    unsafe_allow_html=True,
)

vue, simu, lot, methode = st.tabs(["Vue d'ensemble", "Simuler un client", "Analyser des clients", "Méthode"])

with vue:
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, num(len(df)), "clients anonymisés")
    kpi(c2, pct(taux), "ont résilié leur carte")
    kpi(c3, pct(scores["exactitude"]), "de prédictions justes (jeu de test)")
    kpi(c4, pct(scores["rappel"]), "des résiliations repérées")
    st.write("")

    g1, g2 = st.columns(2, gap="large")
    with g1:
        st.markdown("#### Ce qui pèse dans la décision")
        imp = pd.DataFrame({"Variable": [SHORT[f] for f in FEATURES], "Importance": model.feature_importances_})
        chart = (
            alt.Chart(imp)
            .mark_bar(color=BLEU, cornerRadiusEnd=4, height=18)
            .encode(
                x=alt.X("Importance:Q", axis=alt.Axis(format="%", title=None)),
                y=alt.Y("Variable:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
                tooltip=[alt.Tooltip("Variable:N"), alt.Tooltip("Importance:Q", format=".1%")],
            )
            .properties(height=290)
        )
        st.altair_chart(chart, width="stretch")
        st.caption("L'activité récente compte bien plus que l'âge : un client qui utilise moins sa carte est un client qui s'en va.")
    with g2:
        st.markdown("#### Le signal le plus fort : l'activité")
        legend()
        hist = (
            alt.Chart(df)
            .mark_bar(opacity=0.85, binSpacing=2)
            .encode(
                x=alt.X("Total_Trans_Ct:Q", bin=alt.Bin(maxbins=30), title="Nombre de transactions sur 12 mois"),
                y=alt.Y("count():Q", title="Clients", stack=None, axis=alt.Axis(format="d")),
                color=alt.Color("Statut:N", scale=COULEURS, legend=None),
                tooltip=[alt.Tooltip("Statut:N"), alt.Tooltip("count():Q", title="Clients")],
            )
            .properties(height=270)
        )
        st.altair_chart(hist, width="stretch")
        st.caption("Les clients partis faisaient nettement moins de transactions que ceux qui sont restés.")

with simu:
    st.markdown("#### Réglez le profil d'un client, le modèle répond en direct")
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
    proba = float(model.predict_proba(pd.DataFrame([values]))[0, 1])
    risque = proba >= 0.5
    with right:
        fond = ORANGE if risque else BLEU
        texte = "Client à risque : lui proposer une offre de fidélisation." if risque else "Client stable : aucun signal de départ."
        st.markdown(
            f'<div class="verdict" style="background:{fond}"><span>Probabilité de résiliation</span>'
            f"<b>{pct(proba)}</b><span>{texte}</span></div>",
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown("**Ce client comparé aux autres**")
        med = df.groupby("Statut")[list(FEATURES)].median()
        comp = pd.DataFrame(
            {
                "Indicateur": [SHORT[f] for f in FEATURES],
                "Ce client": [values[f] for f in FEATURES],
                "Médiane clients restés": [round(float(med.loc["Reste", f]), 2) for f in FEATURES],
                "Médiane clients partis": [round(float(med.loc["A résilié", f]), 2) for f in FEATURES],
            }
        )
        st.dataframe(comp, hide_index=True, width="stretch")

with lot:
    st.markdown("#### Passer une liste de clients au modèle")
    source = st.radio(
        "Clients à analyser",
        ("Échantillon du jeu de données", "Mon propre fichier CSV"),
        horizontal=True,
        label_visibility="collapsed",
    )
    data = None
    if source == "Échantillon du jeu de données":
        c1, c2 = st.columns(2)
        n = c1.slider("Nombre de clients", 5, 200, 20)
        seed = c2.number_input("Tirage (graine aléatoire)", 0, 9999, 0)
        data = df.sample(n=n, random_state=int(seed))
    else:
        modele = df[list(FEATURES)].head(5).to_csv(index=False, sep=";").encode("utf-8")
        st.download_button("Télécharger un fichier modèle", modele, "clients-modele.csv", "text/csv")
        fichier = st.file_uploader("Fichier CSV séparé par des points-virgules, avec les sept colonnes du modèle", type="csv")
        if fichier is not None:
            data = pd.read_csv(fichier, sep=";")
            manquantes = [c for c in FEATURES if c not in data.columns]
            if manquantes:
                st.error("Colonnes manquantes : " + ", ".join(manquantes))
                data = None
    if data is not None and len(data):
        proba = model.predict_proba(data[list(FEATURES)])[:, 1]
        connu = "Résilié" in data.columns
        out = data[list(FEATURES)].rename(columns=SHORT).copy()
        out.insert(0, "Risque de résiliation", proba)
        if connu:
            out.insert(1, "Réalité", data["Résilié"].map(STATUT).values)
        a, b = st.columns(2)
        kpi(a, num((proba >= 0.5).sum()), f"clients à risque sur {num(len(data))}")
        if connu:
            juste = ((proba >= 0.5).astype(int) == data["Résilié"].values).mean()
            kpi(b, pct(juste), "de prédictions justes sur cette liste")
        st.write("")
        st.dataframe(
            out.sort_values("Risque de résiliation", ascending=False),
            hide_index=True,
            width="stretch",
            column_config={
                "Risque de résiliation": st.column_config.ProgressColumn(format="percent", min_value=0.0, max_value=1.0),
            },
        )
        st.download_button(
            "Télécharger les résultats", out.to_csv(index=False, sep=";").encode("utf-8"), "predictions.csv", "text/csv"
        )
        if connu:
            st.caption(
                "Ces clients font partie du jeu de données : certains ont servi à l'entraînement. "
                "Le score de référence est celui du jeu de test (Vue d'ensemble)."
            )

with methode:
    etapes = [
        ("01 · données", "BankChurners", f"{num(len(df))} clients anonymisés, dont {pct(taux)} de résiliations : des classes déséquilibrées."),
        ("02 · variables", "7 indicateurs", "Activité, solde, produits détenus, évolution entre trimestres, âge."),
        ("03 · modèle", "Forêt aléatoire", "150 arbres, profondeur limitée, classes rééquilibrées pour ne pas ignorer les départs."),
        ("04 · évaluation", "Jeu de test", f"{num(scores['test'])} clients mis de côté, jamais vus pendant l'entraînement."),
    ]
    for col, (rang, titre, texte) in zip(st.columns(4), etapes):
        col.markdown(f'<div class="step"><em>{rang}</em><b>{titre}</b><p>{texte}</p></div>', unsafe_allow_html=True)
    st.write("")
    m1, m2 = st.columns(2, gap="large")
    with m1:
        st.markdown("#### Résultats sur le jeu de test")
        vn, fp, fn, vp = scores["matrice"].ravel()
        mat = pd.DataFrame(
            {
                "Réalité": ["Est resté", "A résilié"],
                "Prédit : reste": [num(vn), num(fn)],
                "Prédit : va résilier": [num(fp), num(vp)],
            }
        )
        st.dataframe(mat, hide_index=True, width="stretch")
        st.markdown(
            f"- **Exactitude** : {pct(scores['exactitude'])} des clients bien classés.\n"
            f"- **Rappel** : {pct(scores['rappel'])} des départs réels repérés.\n"
            f"- **Précision** : quand le modèle annonce un départ, il a raison dans {pct(scores['précision'])} des cas."
        )
    with m2:
        st.markdown("#### Limites et pistes")
        st.markdown(
            "- Le jeu de données est public : il sert à démontrer la démarche, pas à décider pour une vraie banque.\n"
            "- Rater un départ coûte plus cher qu'envoyer une offre pour rien : le seuil de 50 % pourrait être abaissé.\n"
            "- Le modèle est entraîné à chaque ouverture de la page, dans votre navigateur : aucune donnée ne quitte votre machine."
        )

st.divider()
st.caption(
    "Projet data science · Afolabi Abubacar · "
    "[Code source](https://github.com/King-Afolabi/bank_card) · [Portfolio](https://king-afolabi.github.io/Portfolio/)"
)
