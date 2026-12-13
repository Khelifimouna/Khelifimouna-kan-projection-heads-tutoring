# Plan d'analyse — collecte de décembre 2026 (agents v4)

Rédigé le 12 décembre 2026, **avant tout examen de la justesse des verdicts**. Jusqu'à cette date, seuls des comptages ont été faits : nombre de participants, de réponses, de répétitions, répartition par niveau, version de l'interface et usage de l'indice.

Version des agents : gel GitHub `e6b2e14` (« Frozen version for data collection (agents v4) »). Les règles de l'agent forme, du juge (Gemini 3.6 Flash, prompt P1, mode *escalate*) et du Planner n'ont pas changé pendant la collecte. Les changements d'interface et de banque d'exercices sont datés dans `tests_space_bugs.md`.

## 1. Données
- **Source :** toutes les réponses enregistrées dans le dataset privé `agents-collecte-2026`, de la première réponse (12 décembre 2026) jusqu'à la **clôture** : 300 réponses de correction utilisables ou le 31 décembre 2026, selon ce qui arrive en premier.
- **Exclusions, dans cet ordre :**
  1. les réponses de test : toutes les réponses enregistrées **avant le 12 décembre 2026 à 15:10** (heure du serveur), date à laquelle le lien a été diffusé (première réponse d'un participant : 15:14), ainsi que toute réponse d'un compte des auteurs. L'autrice n'a plus utilisé l'application après la diffusion. Le pseudonyme seul n'est **pas** un critère : des participants ont choisi des pseudonymes commençant par « Test » ;
  2. les exercices de traduction et de rédaction (analysés à part, de façon descriptive) ;
  3. les réponses vides, refusées ou marquées *incomplete* ;
  4. les répétitions : on garde seulement la **première** réponse de chaque apprenant à chaque exercice.
- **Un apprenant = un pseudonyme**, sans tenir compte des majuscules et des espaces (« Lune42 » et « lune42 » sont regroupés). Quand on sait qu'une même personne a utilisé deux pseudonymes, ses réponses sont regroupées.
- Le nombre de réponses retirées à chaque étape sera rapporté.

## 2. Annotation
- Les mêmes 3 niveaux et la même consigne écrite que dans l'article : *non corrigée / partiellement corrigée / entièrement corrigée*.
- **Deux annotatrices internes**, indépendamment, à l'aveugle (sans verdict, statut, score ni version) et dans un ordre aléatoire. Une **enseignante externe** annote les mêmes réponses de façon indépendante.
- **Étiquette de référence :** le consensus des deux annotatrices internes. Les désaccords sont retirés de l'analyse principale et rapportés (nombre, κ entre annotatrices).
- Une case facultative, « reformulation valide », signale les réponses correctes mais différentes de la correction attendue. Elle sert à mesurer la limite connue de l'agent forme. Elle ne change pas l'étiquette.

## 3. Analyses principales (fixées à l'avance)
- **H1 — Agent forme.** Accord avec le consensus : exactitude, κ de Cohen et κ pondéré quadratique, avec un intervalle de confiance à 95 % par bootstrap **par apprenant** (un apprenant donne plusieurs réponses). Le résultat exploratoire de l'article est confirmé si la borne basse de l'intervalle du κ est au-dessus de 0,40 (accord « modéré »).
- **H2 — Agent forme contre juge seul.** Après la clôture, le juge (Gemini 3.6 Flash, prompt P1, une réponse à la fois) est appliqué à **toutes** les réponses retenues. On compare son κ à celui de l'agent forme avec un bootstrap apparié par apprenant. L'agent forme est meilleur si l'intervalle de la différence exclut 0.
- **H3 — Le désaccord des agents signale l'ambiguïté.** On compare le taux de désaccord humain (enseignante externe contre consensus, plus les désaccords entre annotatrices) entre les réponses où l'agent forme et le juge sont en désaccord et celles où ils sont d'accord (test exact de Fisher, bilatéral, 5 %).
- **H4 — Effet sur le Planner.** On rejoue la règle du Planner avec les étiquettes du consensus et avec celles de l'agent forme, puis on rapporte le pourcentage de décisions identiques (monter, rester, descendre).

## 4. Analyses secondaires (descriptives)
- Les résultats de H1 par catégorie (grammaire, conjugaison, orthographe), par niveau CECRL, par version de l'interface, et selon que l'indice a été ouvert ou non.
- Les réponses à trous reconstruites contre les phrases écrites en entier.
- Les verdicts *uncertain* : nombre, et proportion d'erreurs dans ce groupe.
- Les traductions : statistiques descriptives de l'agent sens uniquement (pas d'annotation prévue).
- **Score pondéré par type d'erreur (script `analysis/collecte2026/ponderation.py`)** : chaque erreur de l'exercice et chaque erreur ajoutée par l'apprenant pèse selon sa classe : *structure* (mot manquant, en trop, mauvais mot, ordre) 1,0 ; *forme* (pluriel, accord, forme ou temps du verbe) 0,75 ; *orthographe* 0,5. La classe de chacune des 209 erreurs de la banque est donnée par `classement_erreurs.csv` (classement automatique, relu par une annotatrice **avant** l'examen des annotations). Le score est recalculé hors ligne à partir des réponses enregistrées ; l'application ne l'utilise pas. On rapporte sa corrélation de Spearman avec le consensus (0 / 0,5 / 1) à côté de celle du score actuel. Analyse **exploratoire**.
- **Règle tolérante (champ `label_tolerant`, enregistré à partir de la version ui-v5.4)** : verdict obtenu en ignorant les fautes de frappe hors des erreurs visées par l'exercice. Ce champ n'agit pas sur le système. On compare son κ avec le consensus à celui de l'agent forme, sur les mêmes réponses. Cette comparaison est **exploratoire** : elle sert à préparer une future version de l'agent.

## 5. Règles
- Aucune règle d'agent ne sera modifiée d'après ces données avant la fin de l'analyse.
- Tous les résultats seront rapportés, qu'ils soient favorables ou non.
- Toute analyse ajoutée après coup sera présentée comme **exploratoire**.
- Les réponses des apprenants et les annotations restent privées. Seuls des résultats agrégés seront publiés.
