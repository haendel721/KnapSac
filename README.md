# Sac à dos 0–1 — compte rendu

**Groupe :** … (2 étudiants) · **Mention et niveau :** … M1

| Membre (NOM, prénom) | Adresse Mail | Compte GitHub |
|---|---|---|
| RAINIMAMORISOA Abraham Haendel | bramwalker2@gmail.com | @haendel721 |
| RAKOTOZAFY Sombiniana Sylla | niainasombi345@gmail.com | @sosom714 |

| | |
|---|---|
| **Dépôt** | https://github.com/… |
| **Adresse renseignée dans le [formulaire de rendu](https://docs.google.com/forms/d/e/1FAIpQLSfdw0EA7a1sWar1eDTjVG7BGPA1To9a1hycb2p0MtQXJVK3vQ/viewform)** | Oui / Non |
| **Date du dernier commit** | … |

Sujet : [github.com/AndryRAB/hackathon-sac-a-dos](https://github.com/AndryRAB/hackathon-sac-a-dos) · ISPM — [www.ispm-edu.com](https://www.ispm-edu.com)

---

## 0. Reproduire nos résultats

| | |
|---|---|
| **Langage et version** | Python 3.10 (testé avec Python 3.14) |
| **Bibliothèques utilisées** (et pourquoi) | Bibliothèque standard uniquement pour le solveur (`random`, `math`, `json`, `csv`). `matplotlib` sert seulement à tracer la courbe (`pip install -r requirements.txt`). Les tests utilisent `unittest` (standard). |
| **Générateur pseudo-aléatoire** | `random.Random(graine)` de Python (Mersenne Twister). Un générateur neuf est créé pour chaque couple (réglage, graine). Chaque choix d'objet consomme exactement un nombre `u = rng.random()` dans [0, 1[. |
| **Graines** | 101, 202, 303 (et 101 pour la vérification du tirage pondéré) |
| **Tentatives par graine et par réglage** | 300 (soit 900 par réglage) ; budget du solveur : 300 tentatives |

Commandes pour relancer chaque expérience, depuis la racine du dépôt :

```
pip install -r requirements.txt
python -m unittest -v                     # tests unitaires
python -m experiences.partie1             # Q1, premier contrôle, solveur à budget
python -m experiences.partie2             # Q5, vérification du tirage, qualite_6
python -m experiences.partie3             # Q7, balayage de T sur compromis_10
python -m experiences.courbe              # Q8, figure (lit le CSV de la partie 3)
python -m experiences.approfondissement   # approfondissement
python -m experiences.tout                # tout d'un coup (≈ 4 s)
```

Organisation du dépôt (un mot par fichier ou dossier) :

```
sacados/instance.py            chargement des JSON
sacados/validation.py          valider (Q2)
sacados/tirage.py              qualites, normaliser, softmax, choisir (Q2, Q4)
sacados/solveur.py             tentative, solveur_budget, mesurer (Q3)
experiences/commun.py          protocole (graines, 300 tentatives) et écriture CSV
experiences/partie1.py         expériences de la partie 1
experiences/partie2.py         expériences de la partie 2
experiences/partie3.py         expériences de la partie 3 + probabilité théorique
experiences/courbe.py          figure de la question 8
experiences/approfondissement.py  approfondissement
experiences/tout.py            relance tout
tests/test_sacados.py          tests unitaires
instances/                     les 10 instances du sujet
resultats/                     CSV des mesures
figures/                       courbe
```

Format de nos fichiers CSV de mesures (`partie1_cours3.csv`, `partie2_qualite6.csv`, `partie3_compromis10.csv`, `approfondissement.csv`), une ligne par réglage et par graine :

| Colonne | Sens |
|---|---|
| `experience` | partie1, partie2, partie3 ou approfondissement |
| `instance` | nom de l'instance |
| `politique` | `uniforme`, `glouton` (T = 0) ou `softmax` (T > 0) |
| `critere` | qualité utilisée : `valeur` ou `densite` (normalisée min-max) ; vide pour l'uniforme |
| `temperature` | T (0 pour le glouton, vide pour l'uniforme) |
| `fraction_optimum` | (approfondissement seulement) 0,7, 0,9 ou 1 |
| `cible` | V utilisé |
| `graine` | graine du générateur |
| `tentatives` | nombre de tentatives (300) |
| `succes` | nombre de tentatives ayant produit un témoin |
| `taux` | `succes / tentatives` (arrondi, recalculable) |

Le taux d'un réglage = somme des `succes` de ses trois lignes / somme des `tentatives`.
Deux fichiers annexes : `partie1_solveur_budget.csv` (réponse du solveur par instance et graine) et `partie2_verification_tirage.csv` (fréquences observées du tirage pondéré).

---

## 1. Partie 1 — valider et construire une tentative uniforme

### Question 1 — à la main, sur `cours_3` (K = 6, V = 10)

| Décision x | Ensemble | Poids emporté Σ wᵢxᵢ | Valeur emportée Σ vᵢxᵢ | Verdict du validateur (et raison) |
|---|---|---|---|---|
| (1, 1, 0) | {A, B} | 4 + 3 = 7 | 7 + 5 = 12 | Rejet : capacité dépassée (7 > 6), même si la valeur suffit |
| (1, 0, 0) | {A} | 4 | 7 | Rejet : cible non atteinte (7 < 10) |
| (0, 1, 1) | {B, C} | 3 + 3 = 6 | 5 + 5 = 10 | **Témoin** : 6 ≤ 6 et 10 ≥ 10 |

**Prédiction** de la probabilité de succès d'une tentative uniforme, avec le raisonnement :

Au premier tirage, les trois objets tiennent : chacun a la probabilité 1/3.
- Si A sort (1/3) : poids 4, il reste 2 de place, plus aucun objet ne tient. La tentative s'arrête avec la valeur 7 < 10 : **échec**.
- Si B sort (1/3) : poids 3. A ne tient plus (3 + 4 = 7 > 6), seul C tient : il est tiré avec la probabilité 1. On obtient {B, C} : **succès**.
- Si C sort (1/3) : par symétrie, **succès**.

Probabilité de succès prédite : **P = 2/3 ≈ 0,667**.

### Questions 2 et 3 — nos choix d'implémentation

- **Représentation.** Les objets forment une liste de tuples `(poids, valeur)` ; l'objet *i* est `objets[i]`. Une décision *x* est stockée de deux façons dans la tentative : un tableau de booléens `pris` (le vecteur *x*) pour tester vite si un objet est déjà pris, et la liste `choisis` des indices tels que *x*ᵢ = 1. Un témoin est cette liste d'indices, renvoyée seulement après validation.
- **`valider(objets, K, V, indices)`** renvoie `(ok, raison)`. Les vérifications se font dans cet ordre : (1) chaque indice est un entier dans [0, n−1] ; (2) aucun doublon (`len(set(indices)) == len(indices)`) ; (3) poids total ≤ K ; (4) valeur totale ≥ V. Les deux premières protègent contre une décision mal formée avant tout calcul. Le message de raison explique le premier test qui échoue.
- **Tentative (`sacados/solveur.py`).** On part du sac vide. À chaque tour : (a) si la valeur courante ≥ V, on valide et on renvoie le témoin ; (b) sinon on construit `F = [j for j … if not pris[j] and w_j + poids_courant <= K]`, dans l'ordre croissant des indices ; (c) si `F` est vide, on renvoie `None` ; (d) sinon `choisir` tire **un seul** objet de `F`, qu'on ajoute. Une nouvelle tentative repart toujours d'un sac vide.
- **`choisir(candidats, rng, scores=None, T=None)`** : sans scores, tirage uniforme `candidats[int(u·len)]`. Les cas T = 0 et T > 0 sont décrits à la question 4.

### Premier contrôle

| Instance | Graine | Tentatives | Succès | Taux |
|---|---|---|---|---|
| `cours_3` | 101 | 300 | 188 | 0,627 |
| `cours_3` | 202 | 300 | 206 | 0,687 |
| `cours_3` | 303 | 300 | 208 | 0,693 |
| **Total** | | 900 | 602 | **0,669** |

Écart entre notre prédiction et notre mesure, et explication :

Mesure 0,669 contre une prédiction de 0,667 : l'écart est de +0,002. Chaque tentative est une épreuve de Bernoulli de paramètre p = 2/3. Sur 900 tentatives, l'écart-type du taux mesuré vaut √(p(1−p)/900) ≈ 0,016, et l'écart observé en est bien inférieur. Par graine (300 tentatives), l'écart-type vaut ≈ 0,027 : la graine 101 (0,627) s'écarte de −1,5 écart-type, ce qui reste une fluctuation d'échantillonnage normale. La mesure confirme la prédiction.

Notre solveur à budget sur `cours_3` et sur `impossible_3` (budget utilisé, réponse obtenue, témoin éventuel) :

| Instance | V | Graine | Budget | Réponse | Tentatives utilisées | Témoin |
|---|---|---|---|---|---|---|
| `cours_3` | 10 | 101 | 300 | OUI | 1 | {B, C} |
| `cours_3` | 10 | 202 | 300 | OUI | 1 | {B, C} |
| `cours_3` | 10 | 303 | 300 | OUI | 2 | {B, C} |
| `impossible_3` | 11 | 101 | 300 | INCONNU | 300 | — |
| `impossible_3` | 11 | 202 | 300 | INCONNU | 300 | — |
| `impossible_3` | 11 | 303 | 300 | INCONNU | 300 | — |

**Pourquoi le solveur renvoie-t-il `INCONNU` quand toutes les tentatives échouent ? Que peut-on conclure, et que ne peut-on pas conclure ?**

Le solveur est une méthode **de recherche aléatoire, incomplète**. Un succès fournit une preuve : le témoin, que l'on vérifie avec `valider`, donc la réponse OUI est certaine. Un échec ne prouve rien : les tentatives n'explorent qu'une partie des 2ⁿ décisions, et un témoin pourrait exister sans avoir été tiré. Répondre NON serait donc une affirmation non justifiée. INCONNU est la seule réponse honnête.

Sur `impossible_3`, la réponse est réellement NON : la valeur maximale sans dépasser K = 6 est 10 (l'optimum fourni), et 10 < 11. Mais **ce n'est pas le solveur qui le prouve** : le prouver demande une méthode exacte (énumérer les 8 sous-ensembles, ou programmation dynamique). Ce qu'on peut conclure d'un INCONNU après 300 échecs, c'est seulement que, si un témoin existe, la probabilité p qu'une tentative le trouve est probablement petite : avec la « règle de trois », p < 3/300 = 1 % au niveau de confiance d'environ 95 %.

---

## 2. Partie 2 — du score au tirage

### `qualite_6` : prévision AVANT exécution

Objets : un gros (9, 19), de densité 19/9 ≈ 2,11, et cinq petits (2, 5), de densité 2,5. K = 10, V = 25.

- **Premier choix du glouton par valeur : le gros objet (9, 19)**, car 19 > 5. **Conséquence :** il reste 1 de place, plus aucun petit objet (poids 2) ne tient. Le sac s'arrête à la valeur 19 < 25 : échec à **chaque** tentative (taux prévu 0 %).
- **Premier choix du glouton par densité : un petit objet (2, 5)**, car 2,5 > 2,11. Les cinq petits sont ex aequo, on en tire un au hasard. **Conséquence :** dès le premier petit objet pris, le gros ne tient plus (2 + 9 = 11 > 10). Le glouton prend donc les cinq petits : poids 10, valeur 25 = V, succès à **chaque** tentative (taux prévu 100 %).
- Uniforme (pour comparaison) : on échoue seulement si le gros sort au premier tirage (1/6). Sinon, le même raisonnement mène aux cinq petits. Taux prévu : **5/6 ≈ 0,833**.

### Question 4 — notre tirage pondéré

Dans `sacados/tirage.py`, `choisir` tire **un seul** `u = rng.random()` dans [0, 1[ à chaque appel, quel que soit le mode.

- **T = 0 (glouton)** : on calcule m = max des scores des candidats, on garde ceux dont le score vaut m (à 10⁻¹² près, pour les réels calculés de deux manières), puis on tire uniformément parmi eux avec `int(u·taille)`.
- **T > 0 (softmax)** : on calcule m = maxⱼ∈F qⱼ, aᵢ = exp((qᵢ − m)/T), puis Pᵢ = aᵢ / Σⱼ aⱼ. Soustraire m garantit aᵢ ≤ 1 et évite les débordements de `exp` quand T est petit. Le meilleur candidat a toujours aᵢ = 1.
- **Cumul (`tirer_selon`)** : on parcourt les candidats dans l'ordre de F (indices croissants), on ajoute Pᵢ à un cumul, et on renvoie le premier candidat dont le cumul **dépasse strictement** u.
- **Arrondis** : à cause des flottants, le cumul final peut valoir 0,99999999 au lieu de 1. Si u est encore plus grand, aucun cumul ne le dépasse : la boucle se termine alors sans retour, et on renvoie **le dernier candidat**. Un test unitaire (`test_arrondi`) vérifie ce cas.
- Les scores sont normalisés min-max **une fois par instance** (`normaliser`), sur tous les objets, avant les tentatives.

### Question 5 — calcul à la main (`cours_3`, densités brutes, T = 0,10)

m = 1,75 (densité de A).

| Objet | Densité qᵢ | aᵢ = exp((qᵢ − m)/T) | Pᵢ = aᵢ / Σa | Cumul |
|---|---|---|---|---|
| A | 7/4 = 1,7500 | exp(0) = 1 | 1 / 1,8692 = 0,5350 | 0,5350 |
| B | 5/3 ≈ 1,6667 | exp(−0,8333) = 0,4346 | 0,2325 | 0,7675 |
| C | 5/3 ≈ 1,6667 | 0,4346 | 0,2325 | 1,0000 |

Σa = 1,8692. Somme des probabilités : 0,5350 + 0,2325 + 0,2325 = **1**. Objet tiré pour u = 0,60 : le cumul de A (0,5350) ne dépasse pas 0,60, celui de B (0,7675) le dépasse : **B**.

### Question 6 — vérification et mesures

Vérification du tirage pondéré sur la liste fixe [A, B, C] avec les densités brutes et T = 0,10 : 100 000 tirages, graine 101 (`resultats/partie2_verification_tirage.csv`).

| Objet | Probabilité attendue | Fréquence observée |
|---|---|---|
| A | 0,5350 | 0,5323 |
| B | 0,2325 | 0,2349 |
| C | 0,2325 | 0,2329 |

L'écart-type d'une fréquence sur 100 000 tirages vaut au plus √(0,25/100 000) ≈ 0,0016. Les écarts observés (≤ 0,0027, soit moins de 2 écarts-types) sont compatibles avec un tirage correct.

Mesures sur `qualite_6` (scores normalisés ; graines 101/202/303, 300 tentatives chacune ; `resultats/partie2_qualite6.csv`) :

| Politique | Succès / tentatives | Taux |
|---|---|---|
| Uniforme | 755 / 900 | 0,839 |
| Glouton par valeur | 0 / 900 | 0,000 |
| Glouton par densité | 900 / 900 | 1,000 |

Les gloutons se sont-ils comportés comme prévu ? Comparaison des deux qualités :

Oui, exactement : 0 % pour le glouton par valeur et 100 % pour le glouton par densité, sur les trois graines. L'uniforme mesure 0,839 contre 0,833 prévu. Le glouton est déterministe à l'ordre des ex aequo près : sur une instance donnée, il réussit soit toujours, soit jamais. La **valeur** seule est trompeuse, car elle ignore la place consommée : le gros objet rapporte le plus mais occupe 9 des 10 unités. La **densité** mesure la valeur par unité de capacité, ce qui est la bonne quantité quand la capacité est la ressource rare. C'est elle qu'on retient pour la partie 3.

---

## 3. Partie 3 — trouver un réglage et le justifier

Avant de mesurer, sur `compromis_10` : que se passe-t-il si le tirage favorise presque toujours le plus grand score ? Et si les dix objets sont presque équiprobables ?

Densités normalisées : A = 1 (1,75 brut), B = C = 0,941 (1,667 brut), D1…D7 = 0 (0,333 brut). Le **seul** témoin est {B, C}.

- **Tirage qui favorise presque toujours le plus grand score (T → 0)** : on prend A en premier. A pèse 4, il reste 2 de place, rien ne tient plus et la valeur reste à 7. C'est un **échec quasi systématique** : le glouton est piégé par son premier choix.
- **Objets presque équiprobables (T grand, ou uniforme)** : il faut tirer B ou C en premier (2 chances sur 10), puis l'autre parmi les 8 objets qui tiennent encore (C et D1…D7, A ne tient plus) : 1 chance sur 8. Les 7 objets inutiles « noient » le bon choix : P = 2/10 × 1/8 = **2,5 %**.

Il faut donc une température intermédiaire : assez chaude pour ne pas toujours prendre A, assez froide pour bien choisir au deuxième tirage.

### Question 7 — mesures (graines 101, 202, 303 ; 300 tentatives par graine)

Densités normalisées ; données brutes dans `resultats/partie3_compromis10.csv`. La colonne « théorie » est la probabilité exacte calculée par `taux_theorique` (voir la question 8), donnée pour contrôle.

| Réglage | Succès / tentatives (total des 3 graines) | Taux | Théorie |
|---|---|---|---|
| Uniforme | 20 / 900 | 0,022 | 0,025 |
| Glouton par densité (T = 0) | 0 / 900 | 0,000 | 0,000 |
| T = 0,05 | 341 / 900 | 0,379 | 0,382 |
| T = 0,15 | 503 / 900 | **0,559** | 0,565 |
| T = 0,30 | 390 / 900 | 0,433 | 0,436 |
| T = 0,70 | 121 / 900 | 0,134 | 0,144 |
| T = 2 | 42 / 900 | 0,047 | 0,050 |

### Question 8 — courbe et analyse

![Taux de succès en fonction de T](figures/taux_vs_temperature.png)

Points pâles : taux par graine. Points reliés : total des 3 graines. Carré rouge : glouton (T = 0). Tirets verts : référence uniforme. Pointillés gris : probabilité exacte.

**Meilleur réglage essayé : softmax à T = 0,15, avec 503/900 = 55,9 % de succès**, soit 25 fois l'uniforme (2,2 %), alors que le glouton est à 0 %.

**Explication de sa position** (rôle du premier choix, objets encore admissibles au deuxième tirage) :

Une tentative réussit si et seulement si : (1) **le premier choix** est B ou C, et non A ; (2) **au deuxième tirage**, parmi les objets encore admissibles, C (ou B) et les sept D, on choisit le bon objet. A n'est plus admissible, car 3 + 4 > 6. Le taux de succès est le produit des deux probabilités :

| T | P(A en 1er) | P(B ou C en 1er) | P(bon 2e choix) | Produit |
|---|---|---|---|---|
| 0,05 | 0,619 | 0,381 | 1,000 | 0,382 |
| **0,15** | 0,424 | 0,573 | 0,987 | **0,565** |
| 0,30 | 0,346 | 0,568 | 0,767 | 0,436 |
| 0,70 | 0,221 | 0,407 | 0,354 | 0,144 |
| 2 | 0,139 | 0,270 | 0,186 | 0,050 |

- **Premier choix** : A (score 1) et B, C (0,941) ont des scores **très proches** (écart 0,059). Dès que T est de l'ordre de cet écart, le softmax ne privilégie plus beaucoup A : à T = 0,15, B ou C sortent déjà 57 % du temps. À T = 0,05, A domine encore (62 %).
- **Deuxième choix** : l'écart entre C (0,941) et les D (0) est **grand**. Tant que T reste nettement inférieur à 0,941, C est presque toujours choisi : 98,7 % à T = 0,15. Quand T grandit, les sept D finissent par l'emporter par leur nombre : 35 % de bon choix seulement à T = 0,70.
- **T = 0,15** est donc le meilleur compromis essayé : il est assez chaud pour « casser » le piège du premier choix, et assez froid pour ne pas se laisser noyer au deuxième tirage. La courbe théorique, maximale autour de T ≈ 0,15–0,17, confirme que ce point est proche de l'optimum réel. Les mesures suivent la théorie à moins de 0,01 près.

---

## 4. Approfondissement (facultatif)

Tableau de référence : `resultats/approfondissement.csv` (`python -m experiences.approfondissement`). Cible = ⌈fraction × optimum⌉. Densités normalisées ; 900 tentatives par case.

| Instance | Fraction | Cible | Uniforme | Glouton densité | Softmax T = 0,15 |
|---|---|---|---|---|---|
| independante_12 | 70 % | 86 | 54,3 % | 100 % | 80,9 % |
| independante_12 | 90 % | 110 | 6,3 % | 100 % | 16,3 % |
| independante_12 | 100 % | 122 | 2,0 % | 100 % | 4,0 % |
| independante_24 | 70 % | 211 | 35,9 % | 100 % | 98,6 % |
| independante_24 | 90 % | 271 | 0,0 % | 100 % | 13,2 % |
| independante_24 | 100 % | 301 | 0,0 % | 100 % | 0,0 % |
| independante_48 | 70 % | 410 | 44,8 % | 100 % | 97,6 % |
| independante_48 | 90 % | 527 | 0,0 % | 100 % | 3,4 % |
| independante_48 | 100 % | 585 | 0,0 % | 0,0 % | 0,0 % |
| correlee_12 | 70 % | 124 | 100 % | 100 % | 100 % |
| correlee_12 | 90 % | 159 | 53,6 % | 100 % | 59,7 % |
| correlee_12 | 100 % | 176 | 0,9 % | 0,0 % | 2,0 % |
| correlee_24 | 70 % | 257 | 100 % | 100 % | 100 % |
| correlee_24 | 90 % | 330 | 76,3 % | 100 % | 100 % |
| correlee_24 | 100 % | 366 | 0,1 % | 0,0 % | 5,7 % |
| correlee_48 | 70 % | 514 | 100 % | 100 % | 100 % |
| correlee_48 | 90 % | 661 | 70,3 % | 100 % | 99,0 % |
| correlee_48 | 100 % | 734 | 0,0 % | 0,0 % | 0,0 % |

1. **Deux cibles sur la même instance** (`independante_24`) : en passant de 70 % à 90 % de l'optimum, l'uniforme chute de 35,9 % à 0 %, et le softmax de 98,6 % à 13,2 %. Une cible plus exigeante réduit énormément le nombre de témoins. Les tentatives aléatoires peu guidées ne les trouvent presque plus, alors que le guidage par la densité en trouve encore.
2. **Les trois tailles à fraction d'optimum fixée** (90 %) : dans la famille indépendante, l'uniforme passe de 6,3 % (n = 12) à 0 % (n = 24 et 48), et le softmax de 16,3 % à 13,2 % puis 3,4 %. Dans la famille corrélée, l'uniforme passe de 53,6 % à 76,3 % puis 70,3 %, et le softmax de 59,7 % à 100 % puis 99,0 %.
3. **Comparaison des deux familles.** Corrélée (v = w + 10) : toutes les densités sont proches de 1, donc presque n'importe quel sac bien rempli approche la cible. 70 % est atteint à 100 % par tous, 90 % très souvent. En revanche, l'optimum exact (100 %) exige un remplissage parfait de la capacité. Tout le monde échoue, glouton compris (0 %) : il prend d'abord les objets légers, de meilleure densité, et ne tombe pas sur la combinaison exacte. Indépendante : les densités sont très dispersées, il y a de très bons et de très mauvais objets. Un tirage peu guidé est pénalisé, alors que le glouton par densité atteint même l'optimum exact pour n = 12 et 24 (mais pas pour n = 48).
4. **Effet de la taille, conclusion.** L'effet de la taille **dépend de la famille** : il n'y a pas de règle unique. Quand les bons objets sont rares (indépendante), plus n grandit, plus il y a d'objets médiocres pour « diluer » le tirage, et les taux de l'uniforme et du softmax baissent. Quand tous les objets se valent (corrélée), plus d'objets donne plus de combinaisons pour remplir finement le sac, et les taux à 90 % se maintiennent ou augmentent. Le glouton, déterministe, est à 0 % ou 100 % : il est excellent tant que la densité est un bon guide (90 % partout), et inutile quand il faut une combinaison exacte qu'il ne voit pas (100 % des corrélées, independante_48). Dans ce cas, seul un tirage avec du hasard (softmax : 2,0 % et 5,7 % sur correlee_12/24) garde une chance.
5. **Comment interpréter un taux mesuré de 0 %.** Ce n'est **pas** une preuve d'impossibilité : ici, toutes les cibles sont ≤ optimum, donc un témoin existe toujours. Cela signifie seulement que la probabilité p de succès d'une tentative est trop petite pour être observée avec 900 tentatives. Par la règle de trois, p < 3/900 ≈ 0,33 % (confiance ≈ 95 %). Pour le glouton, 0 % veut dire que sa trajectoire déterministe ne mène jamais au témoin. C'est la version expérimentale du « INCONNU » de la partie 1.

---

## 5. Lien avec l'IA

La fonction de tirage (softmax à température sur des scores, puis un seul tirage u parcourant les probabilités cumulées) est exactement celle qu'utilise un modèle de langage pour choisir le prochain token : T = 0 donne le décodage glouton (« greedy »), un T élevé un texte plus varié mais moins cohérent. Les scores ne seraient plus des densités mais les **logits** produits par le réseau de neurones pour chaque token du vocabulaire, calculés à partir du contexte déjà écrit, et l'ensemble F des candidats admissibles correspondrait à un filtrage du vocabulaire (top-k, top-p).

---

## 6. Conclusion

**Aucune stratégie n'est la meilleure partout ; le bon réglage dépend de la structure de l'instance, et nos mesures le montrent :**

- Quand la densité est un **guide fiable**, le **glouton par densité** est imbattable : 900/900 sur `qualite_6` (uniforme 83,9 %, glouton par valeur 0 %), et 100 % à 90 % de l'optimum sur les 6 instances de l'approfondissement.
- Quand le meilleur premier choix est un **piège** (`compromis_10`), le glouton tombe à **0 %** et l'uniforme à **2,2 %**. Le **softmax à T = 0,15** atteint **55,9 %** (503/900), car il garde un peu de hasard sur les objets presque aussi bons, tout en écartant les objets clairement mauvais.
- La température doit être **calibrée par rapport aux écarts de scores** : assez grande pour départager des objets proches (écart 0,06), et assez petite devant les écarts avec les mauvais objets (écart 0,94). Trop froid (T = 0,05 : 37,9 %) ou trop chaud (T = 2 : 4,7 %), on perd.
- Pour une cible **exacte** sur de grandes instances, toutes les stratégies aléatoires tombent à 0 % (correlee_48, independante_48 à 100 %). Le solveur répond alors INCONNU, ce qui ne permet pas de conclure à l'impossibilité.

---

## 7. Transparence sur l'usage de l'IA

> Les outils d'IA sont **autorisés**, à condition d'être **déclarés ici en totalité**. Un usage non déclaré est sanctionné. Une déclaration honnête n'est jamais pénalisée en elle-même. Chaque membre doit pouvoir expliquer à l'oral tout le code rendu, y compris celui produit avec une IA.

Cochez une case :

- [ ] Aucun membre du groupe n'a utilisé d'outil d'IA pour ce hackathon.
- [x] Un ou plusieurs membres ont utilisé des outils d'IA, détaillés ci-dessous.

### Outils utilisés

| Membre | Outil (nom, version ou modèle) | Usage (comprendre, concevoir, coder, déboguer, rédiger, traduire…) | Parties concernées (fichiers, fonctions, questions) |
|---|---|---|---|
| … | Claude (Anthropic), modèle Claude Opus 5.5, via claude.ai | Comprendre le sujet, concevoir l'architecture, coder, rédiger une première version du compte rendu, expliquer le code | Tout le dépôt : `sacados/`, `experiences/`, `tests/`, calculs des questions 1 et 5, analyse de la partie 3 et de l'approfondissement, ce `README.md` |

### Principales invites (prompts)

1. (…) « J'aurai besoin de ton aide pour compléter un petit projet en classe dans la matière Algo Avancé. Je te donnerai un repo github contenant les détails du devoir […] Normalement, le projet incluera du code, et dans ce cas on choisira soit Python, soit C# […] » + lien vers le dépôt du sujet.
2. (…) Réponses aux questions de l'assistant : « 1 _ Python ; 2 _ on adopte a et b en même temps [l'IA écrit le projet complet ET l'explique partie par partie] ; 3 _ On est 2 pour l'instant ; 4 _ Oui [approfondissement], si possible ; 5 _ Mercredi à 17 heures ».
3. (…) *À compléter avec les questions posées ensuite pour comprendre le code.*

### Ce que nous avons fait des réponses

| Partie | Repris tel quel | Modifié (comment, pourquoi) | Rejeté (pourquoi) |
|---|---|---|---|
| Code `sacados/`, `experiences/`, `tests/` | … | … | … |
| Rédaction du README | … | … | … |

*(À compléter honnêtement par le groupe selon ce qui a été réellement modifié.)*

### Comment nous avons vérifié

- Calculs à la main refaits pour la question 1 (poids et valeurs), la prédiction 2/3 et la question 5 (Pᵢ et cumul, u = 0,60 → B).
- 11 tests unitaires (`python -m unittest -v`) : verdicts de la Q1, indices invalides et doublons, probabilités de la Q5, cas d'arrondi, départage des ex aequo du glouton, INCONNU sur `impossible_3`, reproductibilité avec une graine.
- Confrontation de chaque mesure avec la théorie : 0,669 contre 2/3 sur `cours_3`, 0,839 contre 5/6 sur `qualite_6`, et la probabilité exacte de chaque réglage de `compromis_10` (écart < 0,01).
- Erreur ou limite repérée dans une réponse d'IA : … *(à compléter par le groupe)*

---

## 8. Répartition du travail

| Membre | Contributions principales (parties, fichiers, fonctions) |
|---|---|
| … | … |
| … | … |

---

## 9. Autres aides

Personnes consultées hors du groupe, sites, documentation, livres :

- Énoncé et dépôt du sujet (RABOANARY Heriniaina Andry, ISPM).
- Documentation Python : module `random` (https://docs.python.org/3/library/random.html) et matplotlib (https://matplotlib.org).
- …

---

Nous certifions que ce compte rendu décrit fidèlement le travail du groupe, que la section 7 est complète et que chacun de nous peut expliquer tout le code rendu.

| Membre | Date |
|---|---|
| … | … |
| … | … |
