"""Generate a French PDF report and machine-readable tables from archived results.

Dependency: reportlab. Source metrics remain fractions; displayed scores are /100.
Run: python -m scripts.build_experiment_report
"""
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import statistics as stats
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Preformatted


ROOT = Path(__file__).resolve().parents[1]
NAMES = {"language": "Langue minimale", "min_length_tokens": "Longueur minimale",
         "max_length_tokens": "Longueur maximale", "repetition": "Répétition maximale",
         "alphabetic_fraction": "Fraction alphabétique minimale", "symbol_fraction": "Fraction de symboles maximale"}
METRICS = ["overall", "arithmetic", "gsm8k_easy", "python_math", "mbpp_easy"]


def load(path):
    return json.loads((ROOT / path).read_text())


def results(category):
    return [json.loads(p.read_text()) for p in sorted((ROOT / "experiments" / category).glob("*/results.json"))]


def mean_sd(values):
    return f"{stats.mean(values):.2f} ± {stats.stdev(values):.2f}" if len(values) > 1 else f"{values[0]:.2f}"


def main():
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    fonts = Path("/usr/share/fonts/truetype/dejavu")
    pdfmetrics.registerFont(TTFont("DejaVu", str(fonts / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(fonts / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu", boldItalic="DejaVu-Bold")
    styles = getSampleStyleSheet()
    for name in styles.byName:
        styles[name].fontName = "DejaVu"
    styles["BodyText"].fontSize = 8.7
    styles["BodyText"].leading = 11.7
    styles["BodyText"].spaceAfter = 5
    styles["Heading1"].fontName = styles["Heading2"].fontName = "DejaVu-Bold"
    styles.add(ParagraphStyle(name="SmallTable", fontName="DejaVu", fontSize=7.1, leading=9.4))
    styles.add(ParagraphStyle(name="Prompt", fontName="DejaVu", fontSize=8, leading=11, spaceAfter=6))
    story = []
    def p(text, style="BodyText"):
        story.append(Paragraph(text, styles[style]))
    def heading(text):
        p(text, "Heading1")
    def table(headers, rows, widths=None):
        data = [[Paragraph('<font color="white">' + escape(str(v)) + '</font>', styles["SmallTable"]) for v in headers]]
        data += [[Paragraph(escape(str(v)), styles["SmallTable"]) for v in row] for row in rows]
        t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17334d")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#edf3f7"), colors.white]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.HexColor("#17334d"))]))
        story.append(t)
        story.append(Spacer(1, 0.25 * cm))
    baseline = [load("experiments/baselines/B07/results.json"), *results("baseline_variance")]
    mixture = results("mixture_variance")
    assert len(baseline) == 6 and len(mixture) == 15
    assert all(r["status"] == "completed" for r in baseline + mixture)
    bvals = [100 * r["benchmarks"]["overall"] for r in baseline]
    mvals = [100 * r["benchmarks"]["overall"] for r in mixture]
    groups = {}
    campaign_counts = {}
    for category in ["fineweb_filters", "fineweb_filters_repeat", "fineweb_filters_R03"]:
        rows = results(category)
        campaign_counts[category] = {status: sum(r["status"] == status for r in rows)
                                    for status in sorted({r["status"] for r in rows})}
        for r in rows:
            if r["status"] != "completed":
                continue
            f = r["filter"]
            g = groups.setdefault(f["source"], {"type": f["type"], "threshold": f["threshold"], "scores": []})
            g["scores"].append(100 * r["benchmarks"]["overall"])
    full = {k: v for k, v in groups.items() if len(v["scores"]) == 3}
    best = []
    for kind in NAMES:
        source, g = max(((s, g) for s, g in groups.items() if g["type"] == kind),
                        key=lambda item: stats.mean(item[1]["scores"]))
        best.append((source, g))
    best.sort(key=lambda pair: stats.mean(pair[1]["scores"]), reverse=True)
    pilot = load("results/kimi-pilot-217041.json")
    throughput = load("results/kimi_throughput_summary.json")
    parts = [load(f"results/kimi-throughput-part-{i}.json") for i in range(6)]
    summary = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline": {"n": 6, "scores": bvals, "mean": stats.mean(bvals), "sample_std": stats.stdev(bvals)},
        "mixture_60_20_20": {"n": 15, "scores": mvals, "mean": stats.mean(mvals), "sample_std": stats.stdev(mvals)},
        "filter_campaign_status": campaign_counts,
        "filter_best_thresholds": [{"source": s, **g, "mean": stats.mean(g["scores"]), "sample_std": stats.stdev(g["scores"])} for s, g in best],
        "kimi_completed_scoring": {"documents": sum(r["documents_scored"] for r in parts),
            "kept": sum(r["kept"] for r in parts), "data_flops": sum(r["data_flops"] for r in parts)},
        "active_followup": load("experiments/kimi_resume_217207.json")}
    (out / "report_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    p("Entraîner un petit LLM sous budget de calcul", "Title")
    p("Rapport expérimental — variance, baseline, filtres et sélection par Kimi-K2.5", "Heading2")
    p("CS-433 · Synthèse des campagnes enregistrées · Généré le " + datetime.now(timezone.utc).strftime("%d/%m/%Y à %H:%M UTC"))
    p("<b>État des résultats.</b> 15 configurations de baseline ; 15 répétitions du mélange 60/20/20 ; "
      "5 nouvelles répétitions B07 ; 184 résultats de filtrage terminés sur 186 exécutions prévues ; "
      "211 456 documents jugés par Kimi pendant le test de débit. La reprise Kimi de 3 h 30 (array 217207) "
      "est en cours au moment de la préparation ; ses futures décisions ne sont pas incluses dans les résultats figés ci-dessous.")
    heading("1. Variance : définition, mesure et limites")
    p("Nous avons répété les entraînements à <b>seed 42 fixe</b>. Pour chaque configuration, les corpus préparés, "
      "le tokenizer, l'architecture et les hyperparamètres sont conservés. Les 15 répétitions du mélange utilisent "
      "huit A100-80GB par job sur champollion. Il s'agit d'une mesure de <b>reproductibilité d'exécution</b>, "
      "pas d'une variance entre initialisations indépendantes ni d'un intervalle de confiance sur le test caché.")
    p("Pour les scores x₁, …, xₙ, nous calculons la moyenne x̄ = Σxᵢ/n et l'écart-type échantillonnal "
      "s = √[Σ(xᵢ − x̄)²/(n − 1)]. Les tableaux affichent moyenne ± s en points sur 100. "
      "Un résultat incomplet ou échoué n'est jamais remplacé par zéro. Le score officiel est la moyenne des "
      "quatre accuracies : arithmetic, gsm8k_easy, python_math, mbpp_easy ; chaque sous-benchmark pèse 25 %.")
    table(["Recette", "n", "Moyenne ± s", "Min–max"], [
        ["FineWeb seul, B07 initial inclus", 6, mean_sd(bvals), f"{min(bvals):.2f}–{max(bvals):.2f}"],
        ["FineWeb/FineMath/CodeParrot 60/20/20", 15, mean_sd(mvals), f"{min(mvals):.2f}–{max(mvals):.2f}"]],
        [8*cm, 1*cm, 4*cm, 4*cm])
    p("<b>Interprétation.</b> Le mélange atteint +" + f"{stats.mean(mvals)-stats.mean(bvals):.2f}" +
      " points de moyenne par rapport aux six B07. Les écarts-types sont proches (0,88 contre 0,93). "
      "Cette comparaison suggère un bénéfice du mélange dans nos conditions, mais ne prouve pas une causalité "
      "générale sur la variance. Les seeds ne sont pas indépendantes et B07 initial a été sélectionné dans un sweep.")
    p("Le dataloader parcourt les fichiers/groupes de lignes dans un ordre fixe, partage les données par rang "
      "et réalise un packing déterministe à configuration identique. Le SFT mélange avec random.Random(42). "
      "Le déterminisme strict PyTorch n'est pas activé ; les noyaux GPU/réductions et les changements de matériel "
      "peuvent diverger numériquement. Certaines relances de filtres reprennent un checkpoint avec état de lecture "
      "approximatif. L'identité effective des premiers batches et des poids initiaux entre toutes les exécutions "
      "n'a pas été vérifiée par hash : l'origine précise de la dispersion n'est donc pas établie.")
    story.append(PageBreak())
    heading("2. Baseline et allocation du budget")
    p("La contrainte est C_pretrain + C_SFT + C_RL ≤ 3 × 10¹⁸ FLOPs pour la lignée du modèle soumis. "
      "Les essais exploratoires sont séparés. Le tokenizer BPE 32 768 est fixe. Décodage officiel greedy : "
      "une réponse, au plus 512 nouveaux tokens, batch d'évaluation 256 sur un GPU.")
    sweep = results("baselines")
    by_id = {r["experiment_id"]: r for r in sweep}
    table(["Profondeur / largeur", "SFT 2 %", "SFT 5 %", "SFT 10 %"], [
        [f"d{depth} / {width}", *[f"{100*by_id[f'B{start+j:02d}']['benchmarks']['overall']:.2f}" for j in range(3)]]
        for depth, width, start in [(8,512,1),(10,640,4),(12,768,7),(14,896,10),(16,1024,13)]],
        [6*cm, 3.6*cm, 3.6*cm, 3.8*cm])
    p("Chaque cellule du sweep correspond à une seule exécution. Le meilleur score initial est B07 (11,55). "
      "Le choix de d12 et de 2 % de SFT sert de contrôle aux études suivantes, sans démontrer un optimum universel.")
    table(["Paramètre B07", "Valeur"], [
        ["Architecture", "12 couches, largeur 768, contexte 1024, attention complète"],
        ["Préentraînement", "7 246 étapes × 524 288 tokens = 3 798 990 848 tokens traités"],
        ["SFT", "148 étapes × 524 288 tokens = 77 594 624 tokens traités"],
        ["Mélange SFT", "GSM8K ×4, MBPP ×8, TinyGSM 21k ×1, SmolTalk 46k ×1 ; répété jusqu'à l'horizon"],
        ["Coût", "2,939856e18 prétraining + 6,004674e16 SFT = 2,999903e18 FLOPs (99,997 % de B)"],
        ["Optimisation", "Muon + AdamW ; micro-batch 16/GPU, 8 GPU, accumulation 4 ; seed 42 ; pas de RL"]],
        [4*cm,13*cm])
    p("Mixture 100 % FineWeb signifie l'origine des tokens, pas l'utilisation de FineWeb entier. Nous utilisons "
      "4 shards de sample-10BT (15 shards disponibles), soit 4 188 430 documents bruts, parcourus plusieurs fois. "
      "Le packing peut abandonner des fins de documents ; les parts de mélange sont suivies avant packing.")
    p("Réglages prétraining : embedding_lr=0,3 ; unembedding_lr=0,008 ; matrix_lr=0,02 ; scalar_lr=0,5 ; "
      "weight_decay=0,28 ; warmup=40 ; warmdown=0,65 ; final_lr_frac=0,05. Le script applique ses mises à "
      "l'échelle habituelles. SFT : init_lr_frac=0,8 ; warmup_ratio=0 ; warmdown_ratio=0,5 ; final_lr_frac=0 ; "
      "état optimiseur chargé. Les configurations et commandes archivées font foi.")
    p("Les cinq répétitions B07 donnent 10,09 ± 0,81. Avec l'initial : <b>10,33 ± 0,93</b>. "
      "Scores : " + " ; ".join(f"{v:.2f}" for v in bvals) + ".")
    heading("2.1 Résultats du mélange 60/20/20")
    table(["Sous-benchmark", "FineWeb seul (6 runs)", "60/20/20 (15 runs)"], [
        [m, mean_sd([100*r["benchmarks"][m] for r in baseline]),
         mean_sd([100*r["benchmarks"][m] for r in mixture])] for m in METRICS], [5*cm,6*cm,6*cm])
    p("Sources du mélange : 4 shards FineWeb, 5 FineMath et 4 CodeParrot, sans filtre. Les probes de loss utilisent "
      "les splits val de ces sources, et non les anciens petits probes qui pourraient chevaucher le nouvel entraînement. "
      "Le meilleur run mélange est V09 (14,36). La moyenne ne doit pas être remplacée par ce maximum sélectionné.")
    story.append(PageBreak())
    heading("3. Filtres heuristiques : protocole et résultats")
    p("Six familles, 62 seuils, trois campagnes à seed 42. R01 : 60 réussites et deux résultats manquants "
      "(min 256 : erreur GPU/NVLink ; min 512 : timeout). R02 et R03 : 62 réussites chacune après relances. "
      "Le JSON R01 min 512 reste historiquement 'running' après arrêt brutal, mais Slurm l'a confirmé TIMEOUT ; "
      "il est exclu. Des erreurs NCCL synchronisées pendant R02 n'ont pas de cause racine établie. "
      "g100n042 a été exclu des campagnes suivantes. Les essais utilisent A100/H100 ; un run repris utilise "
      "8 A100-40GB sur a6500. Le matériel et les reprises sont des facteurs de comparaison à signaler.")
    p("Les wrappers originaux utilisaient d8/1 920 étapes et un SFT d'un passage. Ils ont été adaptés à B07, "
      "au batch global fixe et au SFT répété de 148 étapes. Les jobs CPU construisent les sources avant "
      "l'entraînement GPU. La sélection seule est modifiable : pipeline officiel de déduplication, décontamination, "
      "split et manifest conservé. Chaque checkpoint enregistre les fingerprints.")
    table(["Famille", "Meilleur seuil moyen", "n", "Score ± s", "Δ B07"], [
        [NAMES[g["type"]], g["threshold"], len(g["scores"]), mean_sd(g["scores"]),
         f"{stats.mean(g['scores'])-stats.mean(bvals):+.2f}"] for _, g in best],
        [5.8*cm,3*cm,1*cm,4*cm,3.2*cm])
    p("<b>Lecture.</b> Longueur minimale 256 (+0,78, deux runs) et maximale 6 144 (+0,53, trois runs) "
      "sont les candidats les plus intéressants. Avec trois répétitions, le meilleur min est 320 (10,84 ± 1,15). "
      "Les autres gains sont faibles par rapport à la dispersion. Répétition 0,08 : 13,01 → 9,94 → 8,67, "
      "donc pas de bénéfice stable démontré. Les seuils ont été choisis après examen de 62 candidats ; "
      "un biais de sélection et les comparaisons multiples empêchent de présenter ces maxima comme des gains confirmés.")
    p("Longueurs : token_count upstream FineWeb, pas le tokenizer nanochat. Répétition : occurrences redondantes "
      "de 5-grammes dans un document, pas near-dedup entre pages. Alphabet : proportion de lettres parmi les "
      "caractères non blancs ; les chiffres la réduisent. Symboles : ponctuation et opérateurs non alphanumériques, "
      "hors espaces. language_score estime la langue, pas la qualité éducative. Les seuils extrêmes nuisent : "
      "alpha ≥0,99 ≈0,62 ; symboles ≤0,01 ≈0,76 ; langue ≥0,99 ≈2,31 en moyenne.")
    heading("3.1 Combinaison pour préfiltrer avant Kimi")
    p("Intersection : min 256, max 6 144, langue ≥0,93, alphabet ≥0,90, répétition ≤0,08. "
      "Puis limites de longueur resserrées pour réduire le coût de jugement. Audit sur les mêmes quatre shards :")
    audit_paths = ["results/combined_filters_audit.json", "results/combined_filters_2048_audit.json",
                   "results/combined_filters_704_2048_audit.json"]
    audit_rows = []
    for path in audit_paths:
        a = load(path)
        final = a["stages"]["repetition_008"]
        audit_rows.append([f"{a['thresholds']['min_tokens']}–{a['thresholds']['max_tokens']}",
            f"{final['documents']:,}", f"{100*final['documents_fraction']:.2f} %",
            f"{final['upstream_tokens']/1e6:.1f} M", f"{100*final['upstream_tokens_fraction']:.2f} %"])
    table(["Longueur", "Documents", "% documents", "Tokens upstream", "% tokens"], audit_rows,
          [3*cm,3.5*cm,3.5*cm,3.5*cm,3.5*cm])
    p("Audit brut avant déduplication/décontamination : 704–2 048 conserve 737 838 documents et 819,8 M tokens. "
      "La performance de l'intersection n'a pas été testée par entraînement ; les effets des filtres ne s'additionnent pas.")
    story.append(PageBreak())
    heading("4. Sélection par un LLM : Kimi-K2.5")
    p("Checkpoint existant /vast/SHARED/models/Kimi-K2.5 : ~1T paramètres totaux, ~32B actifs/token, "
      "experts INT4 compressed-tensors, activations BF16. Poids ~595 Go décimaux (554 Gio). "
      "Deux nœuds ×8 A100-80GB : ~34,6 Gio de poids/GPU en moyenne avant workspace/cache. "
      "Le chargement et l'inférence ont été validés sur 16 GPU. vLLM 0.35.0 : TP8 intra-nœud, PP2 inter-nœuds, "
      "texte seul, contexte 8 192, max 32 séquences, max 8 192 tokens batchés, eager. Aucune génération synthétique "
      "n'est réinjectée en entraînement : seul le document original accepté est destiné au pipeline officiel.")
    p("Le framework a été installé dans un environnement distinct. Le test CLI sur CPU a initialement échoué "
      "à détecter un GPU ; déplacé au pilote. Un premier lancement GPU a échoué avec 'Stale file handle' "
      "dans le cache FlashInfer partagé ; caches déplacés sur /tmp local. Le pilote suivant a réussi. "
      "Les messages d'arrêt des serveurs après scoring ne doivent pas être confondus avec un échec des décisions.")
    heading("4.1 Règle de jugement")
    p("Chaque requête contient un prompt système de curation et le texte du document délimité. Réponse JSON "
      "contrainte par schéma : quality de 0 à 3, relevance de 0 à 3, keep de 0 à 1. Le client impose "
      "keep = (quality ≥2 ET relevance ≥1), indépendamment du champ keep généré. Température 0, seed 42, "
      "thinking=false, maximum 64 tokens de sortie. Au-delà de 12 000 caractères : extraits début/milieu/fin ; "
      "cette troncature de jugement ne réécrit pas le texte à entraîner.")
    p("Objectif : signal pédagogique substantiel, mathématiques, Python, raisonnement scientifique/technique, "
      "compréhension utile. Rejet : navigation, publicité/SEO, listes numériques sans contexte, répétitions, "
      "fragments incohérents. Le prompt n'interdit pas les chiffres/symboles utiles. Le modèle ne voit pas les "
      "réponses de validation pour décider. Le prompt complet figure en annexe et dans le dépôt.")
    heading("4.2 Débit mesuré et sauvegardes")
    table(["Test", "Documents", "Conservés", "Débit"], [
        ["Pilote 128 documents, 2 nœuds", 128, "5 (3,91 %)", "4,12 docs/s"],
        ["6 réplicas, 12 nœuds, fenêtre 2 h", f"{throughput['documents_scored']:,}",
         "3 249 (1,54 %)", f"{throughput['sum_replica_rates']:.2f} docs/s agrégés"]],
        [6*cm,3.5*cm,4*cm,3.5*cm])
    p("Chaque replica dispose de deux nœuds et de 32 requêtes simultanées. Les documents préfiltrés sont "
      "partitionnés par SHA256 modulo 6 ; aucun document n'est volontairement envoyé à deux instances. "
      "Décisions enregistrées et commit SQLite après chaque réponse ; JSON de progression par bloc. "
      "Le hash de configuration empêche de mélanger des prompts/règles différents. Les caches préexistants "
      "sont parcourus pour ignorer les documents déjà scorés. Les jobs s'arrêtent en avance pour drainer les requêtes.")
    p("Le total 211 456 a été confirmé par comptage SQL. Ce sont ~28,66 % des enregistrements préfiltrés "
      "(les hashes identiques sont dédupliqués au scoring). Débits par replica : 5,42–6,46 docs/s ; "
      "environ 100–104 minutes effectives de scoring dans les fenêtres de deux heures. Le total 34,64 est "
      "la somme des taux locaux, pas un débit end-to-end intégrant file d'attente et chargement.")
    p("Projection : ~5,9 h de scoring pour 737 838 documents sur 12 nœuds, ~4,2 h restantes après le test ; "
      "hors redémarrages et déséquilibres de partitions. L'estimation initiale 49,8 h sur deux nœuds provenait "
      "du petit pilote non représentatif ; elle est remplacée par ce benchmark plus large. La reprise 217207 "
      "demande 3 h 30 par job et peut ne pas suffire à finir. Les six bases restent sur le cluster ; seuls "
      "les rapports compacts sont versionnés.")
    p("C_data déclaré ≈2 ×32e9 ×(tokens d'entrée + sortie), instructions comprises : "
      f"{sum(r['data_flops'] for r in parts):.3e} FLOPs pour le test de débit, plus {pilot['data_flops']:.3e} pour le pilote. "
      "C'est l'estimation conventionnelle du sujet, pas une mesure matérielle incluant toute l'attention. "
      "La quantification INT4 réduit la mémoire sans diviser ce compteur conventionnel. C_data est déclaré "
      "séparément et n'est pas déduit du budget d'entraînement B.")
    p("<b>Limite majeure.</b> Seuls 1,54 % des documents jugés sont acceptés. Aucun entraînement B07 sur la "
      "sélection Kimi n'a encore été réalisé et aucun gain downstream ne peut être annoncé. Il faut auditer "
      "des acceptations/rejets, mesurer tokens uniques et diversité, comparer à un sous-ensemble aléatoire "
      "de taille comparable et construire la source via le pipeline officiel avant entraînement.")
    story.append(PageBreak())
    heading("5. Reproductibilité et bilan")
    p("Configuration JSON utilisée comme entrée ; train.log par run ; results.json issu des checkpoints "
      "et de l'évaluation ; CSV régénéré automatiquement. Tokens traités incluent répétitions et padding SFT. "
      "Les pertes de domaine sont des cross-entropies en nats/token, à distinguer du bpb des logs. "
      "Les durées runtime ×8 sont des GPU-heures réservées incluant compilation et évaluation ; les durées "
      "des relances ne représentent pas toujours le coût total de toutes les tentatives.")
    table(["Campagne", "Résultats terminés", "Branche"], [
        ["Sweep baseline", "15/15", "rayane_mixture"],
        ["Variance B07 / mélange", "5 +15 nouvelles répétitions", "rayane_mixture_variance"],
        ["Filtres R01/R02/R03", "60 +62 +62", "rayane_filtering"],
        ["Pilotes, audits, débit Kimi", "128 pilote +211 456 décisions de débit", "rayane_kimi_selection"]],
        [5*cm,6*cm,6*cm])
    p("Les premiers runs ont été lancés avant commit du code : leurs métadonnées conservent le commit de base "
      "et git_dirty=true ; les archives de source sur /nfs/alili/ sont documentées dans les protocoles. "
      "Un commit postérieur de résultats ne doit pas être présenté comme le commit utilisé lors de ces runs. "
      "Les poids sont sur /nfs/alili/cs433-nanochat, pas dans Git. Les nouvelles soumissions en cours ne "
      "sont pas des résultats terminés. Le présent rapport est un instantané reproductible à partir des JSON inclus.")
    p("<b>Conclusion.</b> Le mélange 60/20/20 donne une moyenne supérieure à FineWeb seul dans ces essais ; "
      "les filtres de longueur ont les gains moyens les plus intéressants mais modestes, avec sélection de seuil "
      "a posteriori. Des heuristiques peuvent réduire le corpus à 17,62 % des documents avant jugement. "
      "Kimi est techniquement utilisable sur deux nœuds par replica ; multiplier les replicas améliore le débit "
      "agrégé. Sa rétention très faible et l'absence de résultat d'entraînement imposent de séparer faisabilité "
      "de sélection et bénéfice mesuré sur les tâches.")
    heading("Annexe A — Les 15 répétitions du mélange")
    table(["Run", "Score /100", "Run", "Score /100", "Run", "Score /100"], [
        sum(([mixture[i+j]["experiment_id"], f"{mvals[i+j]:.2f}"] for j in (0,5,10)), [])
        for i in range(5)], [2.8*cm]*6)
    story.append(PageBreak())
    heading("Annexe B — Tous les seuils, classés par famille")
    p("Moyennes et écarts-types sur les seuls résultats terminés ; deux runs pour min 256 et min 512, "
      "trois pour les 60 autres seuils. B07 de référence : 10,33 ±0,93 sur six runs.")
    for kind in NAMES:
        p(NAMES[kind], "Heading2")
        selected = sorted((g for g in groups.values() if g["type"] == kind), key=lambda g: stats.mean(g["scores"]), reverse=True)
        table(["Seuil", "n", "Moyenne ± s", "Scores individuels"], [
            [g["threshold"], len(g["scores"]), mean_sd(g["scores"]), " ; ".join(f"{v:.2f}" for v in g["scores"])]
            for g in selected], [3*cm,1*cm,5*cm,8*cm])
    story.append(PageBreak())
    heading("Annexe C — Prompt exact du juge")
    prompt = (ROOT / "configs/selection/kimi_prompt.txt").read_text()
    for paragraph in prompt.split("\n\n"):
        p(escape(paragraph).replace("\n", "<br/>"), "Prompt")
    p("Message utilisateur : Assess this document: &lt;document&gt; [texte ou extraits] &lt;/document&gt;", "Prompt")
    p("Références : description du projet CS-433 ; README du dépôt ; documentation vLLM parallelism_scaling ; "
      "model card et config locaux de Kimi-K2.5. Les valeurs expérimentales de ce rapport viennent des JSON "
      "du dépôt, pas de benchmarks publiés de Kimi.")
    def footer(canvas, doc):
        canvas.setFont("DejaVu", 7)
        canvas.setFillColor(colors.HexColor("#536575"))
        canvas.drawString(1.7*cm, 1.1*cm, "CS-433 · Rapport expérimental · Résultats en points sur 100")
        canvas.drawRightString(19.3*cm, 1.1*cm, str(doc.page))
    doc = SimpleDocTemplate(str(out / "rapport_experiences.pdf"), pagesize=(21*cm,29.7*cm),
                            leftMargin=1.7*cm, rightMargin=1.7*cm, topMargin=1.6*cm, bottomMargin=1.7*cm,
                            title="CS433 — Variance, baseline, filtres et sélection LLM", author="Équipe CS-433")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    # Text source is kept alongside the generation script and metrics JSON.
    (out / "README.md").write_text("# Rapport expérimental\n\n"
        "Ouvrir [rapport_experiences.pdf](rapport_experiences.pdf).\n\n"
        "Génération : `python -m scripts.build_experiment_report` (dépendance reportlab ; fontes DejaVu système).\n"
        "Les métriques sources sont dans `report_metrics.json` et les résultats des expériences sous `experiments/`.\n"
        "Ordre : variance, baseline, filtres, sélection Kimi et annexes complètes.\n"
        "Le scoring de reprise 217207 est en cours et exclu de cet instantané.\n")
    print(out / "rapport_experiences.pdf")


if __name__ == "__main__":
    main()
