# 1. Réduire une TFR par bande et par fenêtre

**Spécification proposée pour BIDSForge.** À partir d’une TFR individuelle déjà calculée, produire une courbe temporelle par essai, site et bande. L’utilisateur peut ensuite demander un scalaire par fenêtre. Par exemple, une seule estimation Morlet ou multitaper peut servir à étudier l’évolution de l’alpha, son intégrale sur 0–1 s et sa moyenne sur quatre intervalles de 250 ms. Aucune condition comportementale ni sélection anatomique n’est nécessaire à ce stade.

## Entrées et paramètres

| Entrée proposée | Contrat |
|---|---|
| Dérivé source | Un fichier BIDSForge `time_frequency` HDF5 ou MATLAB par enregistrement, lu par `load_time_frequency_result`. Puissance en dB de forme essai × canal × fréquence × temps, axes physiques, noms de canaux et identifiants locaux d’essais. La baseline enregistrée sert à retrouver la puissance brute lorsque la correction a déjà été appliquée. |
| Bandes | Liste ordonnée de noms uniques et de bornes en Hz, par exemple `alpha = [8, 12]`. Bornes finies, ordonnées et couvertes par l’axe enregistré. Les bandes peuvent se chevaucher. |
| Représentation | `db` par défaut, avec référence 1 V² par défaut ou 1 µV² sur demande, ou `linear` en V². Convertir avant toute intégration. Pour la même puissance, passer de dB re 1 V² à dB re 1 µV² ajoute 120 dB. |
| Baseline | `raw` par défaut. Les modes `diff`, `zscore`, `div` et `log_div` demandent un intervalle de référence en secondes. Il doit être couvert par la TFR enregistrée. |
| Fenêtres | Liste facultative de noms uniques avec début et fin en secondes relatives à l’ancre. Une liste vide produit les courbes seules. En présence de fenêtres, écrire aussi les scalaires avec `time_reduction = integral` par défaut ou `mean`. Des intervalles successifs, glissants ou cumulatifs s’expriment par la même liste de bornes. |

## Ordre exact des opérations

1. Retrouver la puissance brute en dB selon la convention du fichier source. Si elle est corrigée, ajouter `baseline_db` à chaque instant. Vérifier les dimensions et la convention d’écriture. Pour les anciens fichiers, utiliser une convention historique documentée ou demander une indication explicite si elle est indéterminée.
2. Pour chaque essai, site et fréquence, appliquer la baseline **avant** de réduire les axes. Pour `diff` et `zscore`, travailler dans la représentation choisie, soustraire la moyenne de référence et, pour le z-score, diviser par l’écart-type de population. Pour `div` et `log_div`, utiliser la puissance linéaire et sa moyenne arithmétique, puis éventuellement prendre le logarithme naturel du rapport. Échantillonner la baseline sur `[début, fin[`. Un dénominateur nul, une baseline non finie ou insuffisante produit une valeur manquante pour la série concernée.
3. Sélectionner les centres fréquentiels dans la bande, deux bornes incluses. Calculer `trapezoid(P, x=fréquences) / (f_max − f_min)`. Le dénominateur est la largeur **nominale** demandée. Utiliser les points réellement présents, sans interpolation aux bords. Sur une grille logarithmique, cette distinction modifie les valeurs.
4. Chaque fenêtre porte sa propre convention de bornes : `both` pour [début, fin] par défaut, ou `left` pour [début, fin[. En mode `integral`, intégrer par trapèzes aux temps sélectionnés. En mode `mean`, prendre leur moyenne arithmétique. Pour les comptages de Meta insula sur des intervalles contigus, choisir `left` sauf sur le dernier intervalle, fermé aux deux bouts. Les intégrales successives peuvent partager un point de bord. Les bornes d’une fenêtre cumulative restent relatives à la même ancre.
5. Valider que les axes sont finis et strictement croissants. Exiger deux points de fréquence, deux points de baseline et deux temps pour une intégrale, un temps pour une moyenne. Une fenêtre ou une bande impossible sur toute la grille est une erreur de configuration. Une puissance non finie sur le support d’une observation invalide uniquement la réduction concernée. Conserver ses identifiants et son statut.

La référence de Meta insula est l’intégration trapézoïdale sur les deux axes en puissance brute dB re 1 µV². Le premier exemple BIDSForge utilisera ce réglage explicitement. [Algorithme de référence](../../../../meta_insula_analysis/src/power.py) · [Dérivé TFR existant](../../pipelines/time_frequency.md)

## Sorties et identité des observations

Le dérivé proposé, `derivatives/tfr_band_measures/`, contient un HDF5 par source. Les courbes ont les axes **essai × site × bande × temps**. Le fichier mémorise les axes réels, la sélection de points par bande et fenêtre, les paramètres, la référence de puissance, le montage et le chemin relatif des sources. Avec des fenêtres, il contient aussi une table longue `trial_measures`, lisible indépendamment des courbes. Ses métadonnées obligatoires incluent `schema_version=1` et `observation_kind=trial`. Une intégrale temporelle de dB porte l’unité dB·s et sa référence. Une moyenne conserve l’unité de la courbe.

| Champs communs de `trial_measures` version 1 | Signification pour les étapes 1 à 3 |
|---|---|
| `recording_id, trial_id` | Chemin BIDS du signal brut relatif au dataset, identifiant local de la ligne d’essai du producteur. Conserver aussi `anchor_sample` natif, `anchor_code` et `anchor_onset_s` lorsqu’ils sont connus. Pour joindre deux producteurs, utiliser en priorité (enregistrement, échantillon natif, code) vérifié unique. Un identifiant ordinal seul reste local au producteur. |
| `site_id, channel_name` | Identifiant du site dans le sujet et l’implantation, et libellé de sortie. Pour un bipôle, utiliser la paire orientée des contacts si elle est documentée. Pour un ancien fichier ambigu, conserver une clé locale au fichier et la signaler. Le détail de la résolution est décrit à l’étape 4. |
| `measure_id, window_id, value, unit, status` | Une ligne par essai, site, mesure et fenêtre. Exemple de mesure : `tfr_alpha_integral`. `status=ok` accompagne une valeur finie. Une valeur indisponible porte un motif. Le catalogue par `measure_id` conserve producteur, bornes fréquentielles éventuelles, opération, unité et paramètres de calcul. Le catalogue par `window_id` conserve séparément les bornes temporelles demandées et leur fermeture. |

Les identifiants restent lisibles si la racine du dataset est déplacée. Dès l’étape 1, le lecteur utilisera l’identité attestée du site ou une clé locale avec `identity_status`. L’étape 4 pourra résoudre ces clés locales par sa table de correspondance et permettre un regroupement ultérieur sans réécrire les mesures. Un fichier ancien sans ancres certaines peut fournir des courbes et des scalaires locaux. Le lecteur signale cette limite lors d’une demande de rapprochement avec le comportement.

## Implémentation proposée

Ajouter un module `processing/tfr_band_measures` selon les conventions paramètres Pydantic, processeur, résultat, writer et loader. Isoler les deux réductions en fonctions numériques qui reçoivent tableaux et axes. Partager la sélection de puissance brute déjà utilisée par les statistiques TFR. Calculer en précision double par blocs d’essais et conserver l’ordre des axes du dérivé source. Le lecteur existant peut charger le fichier complet en première version. Le writer publiera HDF5 avec métadonnées et table scalaire versionnée. Ce contrat sera repris pour les mesures issues de PSD. [Lecteur existant](../../../bidsforge/processing/time_frequency/result_loader.py) · [Sélection de puissance](../../../bidsforge/processing/time_frequency_stats/processor.py) · [Conventions d’extension](../../add_pipeline_guide.md)

## Critères de recette

- Sur les fréquences 8, 9 et 12 Hz portant les valeurs 0, 0 et 4 à tout instant, la courbe alpha vaut 1,5. Sur les temps 0, 0,5 et 1 s, son intégrale vaut 1,5. Sur 0–0,5 s elle vaut 0,75 et sa moyenne vaut 1,5.
- Sur la bande nominale 8–12 Hz, si seuls 9 et 11 Hz tombent dans la bande sur une grille plus large, une constante de 4 donne 2. Ce cas fixe la convention des bords.
- Pour des moyennes sur [0, 0,25[ puis [0,25, 0,5], le point à 0,25 s appartient uniquement à la seconde fenêtre.
- Tester chaque baseline sur des valeurs connues, dont une référence linéaire de puissances 1 et 9 suivie d’une puissance 10. Le rapport attendu vaut 2 et le log-rapport vaut ln(2). Vérifier que la reconstruction depuis une TFR corrigée et la lecture d’une TFR brute concordent à la précision de stockage.
- Relire une sortie avec et sans fenêtres, une TFR FieldTrip et une TFR Morlet, et un ancien dérivé sans ancres. Un point manquant dans la bande d’un site ne modifie aucun autre site. Les scalaires sont lisibles par le contrat décrit dans [l’étape 2](02-contrastes.md).
