# Résiliation de carte de crédit

Application Streamlit qui prédit si un client risque de résilier sa carte de crédit, pour que la banque lui propose une offre avant son départ.

**Démo en ligne : https://king-afolabi.github.io/bank_card/** (exécutée entièrement dans le navigateur, aucun serveur).

- Données : jeu de données public BankChurners, 10 127 clients anonymisés (16,1 % de résiliations).
- Modèle : forêt aléatoire (scikit-learn) sur sept indicateurs d'activité, classes rééquilibrées.
- Évaluation sur 25 % des clients mis de côté : environ 95 % d'exactitude, près de 9 résiliations sur 10 détectées (les chiffres exacts s'affichent dans l'application).
- Trois écrans : présentation et importance des variables, simulation d'un client, analyse d'un lot de clients.

## Lancer en local

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

## Publication

`index.html` charge l'application avec [stlite](https://github.com/whitphx/stlite) (Streamlit compilé pour le navigateur via Pyodide) : le site est servi gratuitement par GitHub Pages. Le modèle est entraîné au chargement de la page puis gardé en cache.
