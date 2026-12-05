"""
The digest's chrome — every fixed piece of text a reader sees in a digest or an alert email
that the model did not write: the header, the count box, section titles, table headers,
the grounding, accounts, regulatory and audit boxes, the footer, the alert emails.

Why (2026-12-03). The digest body is written in the user's language (`digest.language`,
or `language:` in profile.yaml), but everything around it was English: a French digest
opened on "Local AI Watch · 43 articles analyzed" and ended on "📋 EXECUTION REPORT".
The maintainer: "otherwise it really does not look professional". So every reader-visible
string goes through this module.

How:
- `CHROME_EN` is the reference; `CHROME_FR` is built in (same keys, same placeholders,
  checked by a test). Any other language is translated ONCE by the synthesis model and
  cached under `<data>/i18n/` (trendsonar/i18n.py, the same mechanism as the configurator).
- The translation never costs a digest: no model, bad JSON, a lost placeholder → English
  chrome and a warning (`chrome_and_warning`), never an exception. The outcome is memoised
  per process, so the nodes that render after the first one neither call the model again
  nor retry a failed translation (in daemon mode a failure therefore lasts until restart).
- What stays English: the run-log lines each node writes (`state["run_log"]` summaries) and
  the error messages. They are technical diagnostics for the maintainer, built from many
  dynamic pieces across the package; only the run log's title, column headers, "Total" and
  "Errors" label are chrome.
- Placeholders are plain `{name}` fields: numbers are formatted by the caller first
  (`{expected}` receives "0.4", not 0.4 with a `:.1f` spec), so a translation cannot break a
  format spec.

Catalog values are PLAIN TEXT: the HTML renderers escape them (`html_text`) before they
format them, so a translated label can never inject markup. Markdown strings (the count box,
the degraded-digest and alert texts) go through `_md_to_html`, which escapes too.
"""

import json
import re

from trendsonar import i18n
from trendsonar.paths import profile_paths

CHROME_EN = {
    # Email header, title and footer (synthesize._render_html), default subject (send)
    "watch_title": "{name} Watch",
    "articles_analyzed": "{n} articles analyzed",
    "footer": "Profile {profile} · written by {model}",
    "footer_plain": "Profile {profile}",
    "subject": "{name} Watch — {date}",
    # Sources list and run log (synthesize._render_sources, _render_run_log)
    "sources_title": "📚 SOURCES ({n} articles)",
    "log_title": "📋 EXECUTION REPORT",
    "log_node": "Node",
    "log_summary": "Summary",
    "log_duration": "Duration",
    "log_total": "Total",
    "log_errors": "⚠️ Errors:",
    # The dossier under the letter (trend_digest, since 2026-12-03)
    "background_label": "background",
    "dossier_title": "📒 BEHIND THIS LETTER",
    "dossier_intro": "For whoever wants to check: what each claim rests on, how sure it is, "
                     "and what was set aside.",
    # The count box (in the dossier) and the degraded digests (trend_digest)
    "count_box": "**What the counting detected this week** _(independent sources per week, "
                 "press releases excluded, over {weeks} weeks)_",
    "count_spike": "{observed} sources this week, ≈{expected} expected",
    "count_rise": "{recent} of sources over 4 weeks, against {before} before",
    "count_nothing": "no subject clearly gained independent sources",
    "no_corpus": "## Nothing salient this week\n\nNo article read in full over the last "
                 "two weeks: no material for a digest.",
    "failed_all": "## ⚠️ Digest not written\n\nAn error stopped the writing: `{error}`. "
                  "The articles stay in the database and come back on the next run.",
    # Grounding box (grounding.render_grounding)
    "gr_title": "⚠️ INSUFFICIENTLY SUPPORTED CLAIMS",
    "gr_intro": "{n} passage(s) present a trend without the required number of independent "
                "sources.",
    "gr_intro_of": "{n} passage(s) out of {total} trend claim(s) present a trend without the "
                   "required number of independent sources.",
    "gr_all_flagged": "No trend claim in this digest is properly supported.",
    "gr_check": "Check the articles before relying on it.",
    "gr_count": "{n} independent source(s) out of the {required} required — {sources}",
    "gr_no_source": "no source cited",
    "gr_note": "Deterministic count of the distinct sources cited per section (from one "
               "heading to the next). Two articles from the same outlet count as one source.",
    # Figures box (grounding.render_figures)
    "fig_title": "⚠️ FIGURES MISSING FROM THE CITED ARTICLES",
    "fig_intro": "{n} passage(s) write a figure that none of the cited articles contains. "
                 "Check before reusing it.",
    "fig_not_found": "{figures} — not found in {cited}",
    "fig_note": "Deterministic comparison with the full text of the articles. Lines citing "
                "an article not read in full are not checked.",
    # Accounts box (accounts.render_signals) and its built-in event categories
    "acc_title": "🎯 SIGNALS ON YOUR ACCOUNTS",
    "acc_account": "Account",
    "acc_event": "Event",
    "acc_article": "Article",
    "acc_untitled": "(untitled)",
    "acc_more": "… and {n} more signal(s) not shown.",
    "acc_note": "Deterministic matching: account name and trigger word in the title or "
                "summary of a new article. No model is involved — check by opening the "
                "article.",
    "ev_funding": "Funding round",
    "ev_acquisition": "Acquisition / sale",
    "ev_leadership": "Leadership / hiring",
    "ev_fund": "New fund",
    "ev_difficulties": "Difficulties",
    # Regulatory box (regulatory.render_calendar_html) and its countdown
    "reg_title": "📅 REGULATORY DEADLINES",
    "reg_recent": "Recently entered into application",
    "reg_official": "official text",
    "reg_note": "Dates taken from the official texts (EUR-Lex, service-public.gouv.fr) and "
                "maintained by hand in a versioned file. No model is involved. A directive "
                "date is the Union's: the French transposition may shift it.",
    "cd_today": "today",
    "cd_one_day": "1 day",
    "cd_days": "{n} days",
    "cd_one_month": "1 month",
    "cd_months": "{n} months",
    "cd_in": "in {amount}",
    "cd_ago": "{amount} ago",
    # Audit summary under the digest (audit._render_audit)
    "au_title": "🔍 DIGEST COUNTER-REVIEW",
    "au_not_rated": "not rated",
    "au_read_first": "To read first",
    "au_criterion": "Criterion",
    "au_rating": "Rating",
    "au_not_in_overall": "not in the overall rating",
    "au_why_rating": "Why this rating",
    "au_pointer": "Full audit report — strengths, defects, biases, diagnosis of the "
                  "pipeline — at the bottom of this email.",
    "au_disclaimer": "This judgment is itself produced by a language model. It flags "
                     "doubts, it does not settle them.",
    "au_searches": "{n} web searches",
    "au_tokens": "{tokens_in}→{tokens_out} tokens",
    "au_cost_subscription": "${cost} at API list price, covered by the Claude subscription",
    "au_average": "average of the {n} previous audits: {average}/10",
    "au_unavailable": "🔍 Counter-review unavailable for this digest: {message}",
    "crit_grounding": "Factual grounding",
    "crit_overreach": "Resistance to over-interpretation",
    "crit_representativeness": "Representativeness",
    "crit_diversity": "Source diversity",
    "crit_neutrality": "Neutrality",
    "crit_clarity": "Clarity for a new reader",
    # Full audit report at the bottom (audit._render_audit_report)
    "au_report_title": "🔍 FULL AUDIT REPORT",
    "au_explained": "Each rating explained",
    # the colon after a label: French puts a (no-break) space before it
    "colon": ":",
    "au_why": "Why",
    "au_good": "What is right",
    "au_missing": "What is wrong or missing",
    "au_to_improve": "What would raise it",
    "au_strengths": "What works — to keep",
    "au_defects": "Defects",
    "au_biases": "Biases",
    "au_diagnosis": "Why the pipeline produced this — and what to change",
    "au_symptom": "Symptom",
    "au_cause": "Likely cause",
    "au_stage": "Stage",
    "au_change": "Change",
    "au_effect": "Effect",
    "au_observed": "observed",
    "au_hypothesis": "hypothesis",
    "au_proposals": "Proposals only: nothing is changed automatically. Recurring ones are "
                    "worth a fix — run /audit-review.",
    "au_missed": "What the review missed",
    "sev_high": "high",
    "sev_medium": "medium",
    "sev_low": "low",
    "stage_sources": "Sources",
    "stage_filter": "Filter",
    "stage_selection": "Selection",
    "stage_brief": "Brief",
    "stage_instructions": "Instructions",
    "stage_local_model": "Local model",
    "stage_checks": "Checks",
    # Alert emails (main.send_alert, main.send_failure)
    "alert_cancelled": "⚠️ Run cancelled — {title}",
    "alert_claude_title": "Claude Code not available",
    "alert_claude_fix": "Install Claude Code, or set `llm.claude_bin` in settings.yaml to "
                        "its full path (systemd units have a minimal PATH).",
    "alert_ollama_title": "Ollama model(s) not found",
    "alert_ollama_fix": "Check `ollama list` and settings.yaml, then reinstall the model "
                        "(`ollama pull <name>`) or change the config.",
    "alert_not_launched": "The pipeline was not launched so as not to consume today's "
                          "articles without being able to score them.",
    "failure_title": "❌ Run interrupted — {error_type}",
    "failure_error": "The pipeline stopped on an unexpected error: {error}",
    "failure_nothing_seen": "No article was marked as seen: they will all be picked up "
                            "again on the next run.",
    "failure_trace": "End of the trace (full in {command}):",
    # Report and email of v2 (trendsonar/report.py)
    "rp_window": "Window: {start} → {end}",
    "rp_tallies_title": "Step by step",
    "rp_t_collect": "1. Collect — {articles} articles from {sources} sources{failed}{search}",
    "rp_t_failed": " ({n} failed)",
    "rp_t_search": " · search {kept} kept / {rejected} rejected",
    "rp_t_clean": "2. Clean — {parts}",
    "rp_t_newsletter": "3. Newsletter — {summaries} summaries ({new} new){failed}",
    "rp_t_analysis_failed": " · {n} analysis failure(s)",
    "rp_t_similar": "4. Similarities — {theses} theses · {links} link(s) · {subjects} "
                    "recurring subject(s) · {trends} trend(s)",
    "rp_c_ok": "{n} complete",
    "rp_c_short": "{n} too short",
    "rp_c_paywall": "{n} paywall",
    "rp_c_duplicate": "{n} duplicate(s)",
    "rp_c_empty": "{n} empty",
    "rp_c_blocked": "{n} blocked",
    "rp_c_failed": "{n} failed",
    "rp_c_refused": "{n} refused",
    "rp_g_ok": "Complete",
    "rp_g_short": "Too short",
    "rp_g_paywall": "Paywall",
    "rp_g_duplicate": "Duplicates",
    "rp_g_empty": "Empty",
    "rp_g_blocked": "Blocked",
    "rp_g_failed": "Failed (retried next run)",
    "rp_g_refused": "Refused (retried next run)",
    "rp_h_collect": "1. Collect",
    "rp_h_clean": "2. Clean",
    "rp_h_newsletter": "3. The newsletter",
    "rp_h_analysis": "4. Analysis",
    "rp_h_similar": "5. Similarities and subjects",
    "rp_h_digest": "6. The digest",
    "rp_h_audit": "7. Audit",
    "rp_h_log": "8. Run log",
    "rp_news_title": "The newsletter of the week",
    "rp_col_source": "Source",
    "rp_col_entries": "Entries",
    "rp_col_window": "In window",
    "rp_col_kept": "Kept",
    "rp_col_error": "Error",
    "rp_col_cosine": "Cosine",
    "rp_col_verdict": "Verdict",
    "rp_col_site": "Site",
    "rp_col_date": "Date",
    "rp_col_title": "Title",
    "rp_col_thesis": "Thesis",
    "rp_search_title": "Search",
    "rp_kept": "kept",
    "rp_rejected": "rejected",
    "rp_articles_by_source": "Articles by source",
    "rp_chars": "{n} characters",
    "rp_cached": "cached",
    "rp_duplicate_of": "duplicate of",
    "rp_not_analysed": "not analysed",
    "rp_kind": "Kind",
    "rp_v_same_claim": "same claim",
    "rp_v_same_object": "same object",
    "rp_v_contrary": "contrary",
    "rp_v_unrelated": "unrelated",
    "rp_subjects_title": "Subjects",
    "rp_sites": "{n} site(s)",
    "rp_trend_yes": "trend",
    "rp_trend_no": "not a trend",
    "rp_attached": "The full report of every step is attached.",
    "rp_no_trend": "No subject comes back this week: no thesis of the week is put forward by "
                   "enough independent sites, earlier ones included. The newsletter below "
                   "covers every article read.",
    "rp_digest_failed": "The trend section could not be written this week (see the run log). "
                        "The newsletter below covers every article read.",
    "rp_more_titles": "{n} more article(s), titles only: the full summaries are in the "
                      "attached report.",
}

# French, built in: the maintainer's language and the first digests'. Informal "tu", like
# the configurator and the digests themselves.
CHROME_FR = {
    "watch_title": "Veille {name}",
    "articles_analyzed": "{n} articles analysés",
    "footer": "Profil {profile} · rédigé par {model}",
    "footer_plain": "Profil {profile}",
    "subject": "Veille {name} — {date}",
    "sources_title": "📚 SOURCES ({n} articles)",
    "log_title": "📋 RAPPORT D'EXÉCUTION",
    "log_node": "Étape",
    "log_summary": "Résumé",
    "log_duration": "Durée",
    "log_total": "Total",
    "log_errors": "⚠️ Erreurs :",
    "background_label": "contexte",
    "dossier_title": "📒 LES COULISSES DE CETTE LETTRE",
    "dossier_intro": "Pour qui veut vérifier : sur quoi repose chaque affirmation, avec quel "
                     "degré de confiance, et ce qui a été écarté.",
    "count_box": "**Ce que le comptage a détecté cette semaine** _(sources indépendantes par "
                 "semaine, communiqués exclus, sur {weeks} semaines)_",
    "count_spike": "{observed} sources cette semaine, ≈{expected} attendues",
    "count_rise": "{recent} des sources sur 4 semaines, contre {before} avant",
    "count_nothing": "aucun sujet n'a nettement gagné de sources indépendantes",
    "no_corpus": "## Rien de saillant cette semaine\n\nAucun article lu en entier sur "
                 "les deux dernières semaines : pas de matière pour un digest.",
    "failed_all": "## ⚠️ Digest non rédigé\n\nUne erreur a empêché l'écriture : `{error}`. "
                  "Les articles restent en base, ils seront repris au prochain run.",
    "gr_title": "⚠️ AFFIRMATIONS INSUFFISAMMENT ÉTAYÉES",
    "gr_intro": "{n} passage(s) présentent une tendance sans le nombre requis de sources "
                "indépendantes.",
    "gr_intro_of": "{n} passage(s) sur {total} affirmation(s) de tendance présentent une "
                   "tendance sans le nombre requis de sources indépendantes.",
    "gr_all_flagged": "Aucune affirmation de tendance de ce digest n'est correctement étayée.",
    "gr_check": "Vérifie les articles avant de t'y fier.",
    "gr_count": "{n} source(s) indépendante(s) sur les {required} requises — {sources}",
    "gr_no_source": "aucune source citée",
    "gr_note": "Décompte déterministe des sources distinctes citées par section (d'un titre "
               "au suivant). Deux articles du même média comptent pour une seule source.",
    "fig_title": "⚠️ CHIFFRES ABSENTS DES ARTICLES CITÉS",
    "fig_intro": "{n} passage(s) écrivent un chiffre qu'aucun des articles cités ne "
                 "contient. À vérifier avant de le reprendre.",
    "fig_not_found": "{figures} — introuvable(s) dans {cited}",
    "fig_note": "Comparaison déterministe avec le texte intégral des articles. Les lignes "
                "qui citent un article non lu en entier ne sont pas vérifiées.",
    "acc_title": "🎯 SIGNAUX SUR TES COMPTES",
    "acc_account": "Compte",
    "acc_event": "Événement",
    "acc_article": "Article",
    "acc_untitled": "(sans titre)",
    "acc_more": "… et {n} autre(s) signal(aux) non affiché(s).",
    "acc_note": "Correspondance déterministe : nom du compte et mot déclencheur dans le titre "
                "ou le résumé d'un nouvel article. Aucun modèle n'intervient — vérifie en "
                "ouvrant l'article.",
    "ev_funding": "Levée de fonds",
    "ev_acquisition": "Acquisition / cession",
    "ev_leadership": "Direction / recrutement",
    "ev_fund": "Nouveau fonds",
    "ev_difficulties": "Difficultés",
    "reg_title": "📅 ÉCHÉANCES RÉGLEMENTAIRES",
    "reg_recent": "Entrées en application récemment",
    "reg_official": "texte officiel",
    "reg_note": "Dates relevées dans les textes officiels (EUR-Lex, service-public.gouv.fr) "
                "et tenues à la main dans un fichier versionné. Aucun modèle n'intervient. "
                "La date d'une directive est celle de l'Union : la transposition française "
                "peut la décaler.",
    "cd_today": "aujourd'hui",
    "cd_one_day": "1 jour",
    "cd_days": "{n} jours",
    "cd_one_month": "1 mois",
    "cd_months": "{n} mois",
    "cd_in": "dans {amount}",
    "cd_ago": "il y a {amount}",
    "au_title": "🔍 CONTRE-EXPERTISE DU DIGEST",
    "au_not_rated": "non noté",
    "au_read_first": "À lire en premier",
    "au_criterion": "Critère",
    "au_rating": "Note",
    "au_not_in_overall": "hors note globale",
    "au_why_rating": "Pourquoi cette note",
    "au_pointer": "Rapport d'audit complet — points forts, défauts, biais, diagnostic du "
                  "pipeline — en bas de ce message.",
    "au_disclaimer": "Ce jugement est lui-même produit par un modèle de langage. Il signale "
                     "des doutes, il ne les tranche pas.",
    "au_searches": "{n} recherches web",
    "au_tokens": "{tokens_in}→{tokens_out} tokens",
    "au_cost_subscription": "{cost} $ au tarif public de l'API, couverts par l'abonnement "
                            "Claude",
    "au_average": "moyenne des {n} audits précédents : {average}/10",
    "au_unavailable": "🔍 Contre-expertise indisponible pour ce digest : {message}",
    "crit_grounding": "Ancrage factuel",
    "crit_overreach": "Résistance à la surinterprétation",
    "crit_representativeness": "Représentativité",
    "crit_diversity": "Diversité des sources",
    "crit_neutrality": "Neutralité",
    "crit_clarity": "Clarté pour un nouveau lecteur",
    "au_report_title": "🔍 RAPPORT D'AUDIT COMPLET",
    "au_explained": "Chaque note expliquée",
    "colon": "\u00a0:",
    "au_why": "Pourquoi",
    "au_good": "Ce qui est juste",
    "au_missing": "Ce qui est faux ou manque",
    "au_to_improve": "Ce qui la ferait monter",
    "au_strengths": "Ce qui marche — à garder",
    "au_defects": "Défauts",
    "au_biases": "Biais",
    "au_diagnosis": "Pourquoi le pipeline a produit cela — et quoi changer",
    "au_symptom": "Symptôme",
    "au_cause": "Cause probable",
    "au_stage": "Étape",
    "au_change": "Changement",
    "au_effect": "Effet",
    "au_observed": "observé",
    "au_hypothesis": "hypothèse",
    "au_proposals": "Propositions seulement : rien n'est changé automatiquement. Celles qui "
                    "reviennent méritent une correction — lance /audit-review.",
    "au_missed": "Ce que la revue a manqué",
    "sev_high": "élevée",
    "sev_medium": "moyenne",
    "sev_low": "faible",
    "stage_sources": "Sources",
    "stage_filter": "Filtre",
    "stage_selection": "Sélection",
    "stage_brief": "Résumé",
    "stage_instructions": "Consignes",
    "stage_local_model": "Modèle local",
    "stage_checks": "Vérifications",
    "alert_cancelled": "⚠️ Exécution annulée — {title}",
    "alert_claude_title": "Claude Code indisponible",
    "alert_claude_fix": "Installe Claude Code, ou indique son chemin complet dans "
                        "`llm.claude_bin` (settings.yaml) : les unités systemd ont un PATH "
                        "minimal.",
    "alert_ollama_title": "Modèle(s) Ollama introuvable(s)",
    "alert_ollama_fix": "Vérifie `ollama list` et settings.yaml, puis réinstalle le modèle "
                        "(`ollama pull <name>`) ou change la configuration.",
    "alert_not_launched": "Le pipeline n'a pas été lancé, pour ne pas consommer les articles "
                          "du jour sans pouvoir les noter.",
    "failure_title": "❌ Exécution interrompue — {error_type}",
    "failure_error": "Le pipeline s'est arrêté sur une erreur inattendue : {error}",
    "failure_nothing_seen": "Aucun article n'a été marqué comme vu : ils seront tous repris "
                            "au prochain run.",
    "failure_trace": "Fin de la trace (complète dans {command}) :",
    # Rapport et email de la v2 (trendsonar/report.py)
    "rp_window": "Fenêtre : {start} → {end}",
    "rp_tallies_title": "Étape par étape",
    "rp_t_collect": "1. Collecte — {articles} articles de {sources} sources{failed}{search}",
    "rp_t_failed": " ({n} en échec)",
    "rp_t_search": " · recherche {kept} gardés / {rejected} écartés",
    "rp_t_clean": "2. Nettoyage — {parts}",
    "rp_t_newsletter": "3. Newsletter — {summaries} résumés ({new} nouveaux){failed}",
    "rp_t_analysis_failed": " · {n} échec(s) d'analyse",
    "rp_t_similar": "4. Similarités — {theses} thèses · {links} lien(s) · {subjects} "
                    "sujet(s) récurrent(s) · {trends} tendance(s)",
    "rp_c_ok": "{n} complets",
    "rp_c_short": "{n} trop courts",
    "rp_c_paywall": "{n} derrière paywall",
    "rp_c_duplicate": "{n} doublon(s)",
    "rp_c_empty": "{n} vides",
    "rp_c_blocked": "{n} bloqués",
    "rp_c_failed": "{n} en échec",
    "rp_c_refused": "{n} refusés",
    "rp_g_ok": "Complets",
    "rp_g_short": "Trop courts",
    "rp_g_paywall": "Derrière paywall",
    "rp_g_duplicate": "Doublons",
    "rp_g_empty": "Vides",
    "rp_g_blocked": "Bloqués",
    "rp_g_failed": "En échec (repris au prochain run)",
    "rp_g_refused": "Refusés (repris au prochain run)",
    "rp_h_collect": "1. Collecte",
    "rp_h_clean": "2. Nettoyage",
    "rp_h_newsletter": "3. La newsletter",
    "rp_h_analysis": "4. Analyse",
    "rp_h_similar": "5. Similarités et sujets",
    "rp_h_digest": "6. Le digest",
    "rp_h_audit": "7. Audit",
    "rp_h_log": "8. Journal d'exécution",
    "rp_news_title": "La newsletter de la semaine",
    "rp_col_source": "Source",
    "rp_col_entries": "Entrées",
    "rp_col_window": "Dans la fenêtre",
    "rp_col_kept": "Gardés",
    "rp_col_error": "Erreur",
    "rp_col_cosine": "Cosinus",
    "rp_col_verdict": "Verdict",
    "rp_col_site": "Site",
    "rp_col_date": "Date",
    "rp_col_title": "Titre",
    "rp_col_thesis": "Thèse",
    "rp_search_title": "Recherche",
    "rp_kept": "gardé",
    "rp_rejected": "écarté",
    "rp_articles_by_source": "Articles par source",
    "rp_chars": "{n} caractères",
    "rp_cached": "en cache",
    "rp_duplicate_of": "doublon de",
    "rp_not_analysed": "non analysé",
    "rp_kind": "Genre",
    "rp_v_same_claim": "même affirmation",
    "rp_v_same_object": "même objet",
    "rp_v_contrary": "contraire",
    "rp_v_unrelated": "sans rapport",
    "rp_subjects_title": "Sujets",
    "rp_sites": "{n} site(s)",
    "rp_trend_yes": "tendance",
    "rp_trend_no": "pas une tendance",
    "rp_attached": "Le rapport complet de chaque étape est en pièce jointe.",
    "rp_no_trend": "Aucun sujet ne revient cette semaine : aucune thèse de la semaine n'est "
                   "défendue par assez de sites indépendants, en comptant les plus anciens. "
                   "La newsletter ci-dessous couvre tous les articles lus.",
    "rp_digest_failed": "La section des tendances n'a pas pu être écrite cette semaine (voir le "
                        "journal d'exécution). La newsletter ci-dessous couvre tous les "
                        "articles lus.",
    "rp_more_titles": "{n} article(s) de plus, titres seulement : les résumés complets "
                      "sont dans le rapport en pièce jointe.",
}

# Built-in catalogs by language code
BUILTIN = {"en": CHROME_EN, "fr": CHROME_FR}

TRANSLATE_PROMPT = """Translate the values of this JSON object into {language}. They are the
fixed labels of an email newsletter that explains the trends of a domain each week: section
titles, table headers and short notes addressed to its reader informally. Keep every key
unchanged; keep every placeholder in braces (like {{n}} or {{name}}) exactly as it is; keep
emoji, symbols (→ ≈ · —), Markdown marks (**, _, ##, backticks), commands and file names
unchanged; keep the line breaks of a value. Return the JSON object only.

{messages}"""

# Month names for the dates shown to the reader. Other languages keep the ISO date: a date
# written in the wrong language is worse than an unambiguous one.
MONTHS = {
    "en": ["January", "February", "March", "April", "May", "June", "July", "August",
           "September", "October", "November", "December"],
    "fr": ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
           "septembre", "octobre", "novembre", "décembre"],
}

# Outcome of a translation, per (language, cache folder), for the life of the process
_MEMO: dict[tuple[str, str], tuple[dict, str]] = {}


def language_code(profile: dict) -> str:
    """
    The digest language as a code for `<html lang>` and the built-in catalogs: "fr", "en".
    Accepts a code or a known name in the configuration ("fr", "French"); another short
    code passes through ("de"); a name with no known code ("Catalan") gives "und", the
    BCP 47 tag for an undetermined language — better than claiming "en".
    """
    from trendsonar.nodes.synthesize import LANGUAGE_NAMES, digest_language
    raw = str(profile.get("language")
              or ((profile.get("settings") or {}).get("digest") or {}).get("language")
              or "en").strip().lower()
    if raw in LANGUAGE_NAMES:
        return raw
    name = digest_language(profile).lower()
    for code, known in LANGUAGE_NAMES.items():
        if known.lower() == name:
            return code
    # "français" written in the configuration: the maintainer's language deserves its alias
    if raw in ("français", "francais"):
        return "fr"
    return raw if re.fullmatch(r"[a-z]{2,3}(?:-[a-z0-9]{2,8})?", raw) else "und"


def display_date(iso_date: str, code: str = "en") -> str:
    """
    A date as the reader reads it: "3 December 2026", "3 décembre 2026" ("1er" on the first,
    the French usage). ISO for any other language and for an unreadable date.
    """
    months = MONTHS.get(_primary(code or ""))
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", iso_date or "")
    if not months or not m or not 1 <= int(m.group(2)) <= 12:
        return iso_date
    day = int(m.group(3))
    day_text = "1er" if _primary(code or "") == "fr" and day == 1 else str(day)
    return f"{day_text} {months[int(m.group(2)) - 1]} {m.group(1)}"


def html_text(t: dict, key: str, **values) -> str:
    """
    A catalog message for an HTML context: the message is escaped FIRST, then formatted, so
    `values` may carry markup the caller built and escaped itself (links, numbers in
    <strong>), while a translated label can never inject any. Quotes are left alone: the
    labels only go into text nodes, and a French apostrophe would otherwise show as &#x27;
    in some mail clients (same choice as the audit's reviewer text).
    """
    import html
    return html.escape(t[key], quote=False).format(**values)


def chrome_and_warning(profile: dict, translate: bool = True) -> tuple[dict, str]:
    """
    The chrome catalog for the profile's digest language, and a warning ("" if none) when a
    translation was needed and failed — English is then returned. Never raises.

    `translate=False` never calls a model (alert emails: Ollama may be what is down); it
    still uses a translation already cached on disk or in this process.
    """
    code = language_code(profile)
    if _primary(code) in BUILTIN:                # "fr-FR", "en-GB": the built-in catalog
        return BUILTIN[_primary(code)], ""
    try:
        from trendsonar.nodes.synthesize import digest_language
        language = digest_language(profile)
        cache_dir = _cache_dir(profile)
    except Exception as e:                    # no usable paths: English, said once
        return CHROME_EN, f"chrome: email labels left in English ({e})"
    key = (language.lower(), str(cache_dir))
    if key in _MEMO:
        return _MEMO[key]
    cache = cache_dir / i18n.cache_name(language, "chrome")
    cached = i18n.load_cached(cache, CHROME_EN)
    if cached is not None:
        _MEMO[key] = (cached, "")
        return _MEMO[key]
    if not translate:
        return CHROME_EN, ""
    try:
        from trendsonar.llm import chat_model
        # The synthesis model (the better writer), no thinking, JSON mode: one short call
        settings = profile.get("settings") or {}
        # the writer's num_ctx: the same model at another size is reloaded right after
        llm = chat_model(settings, "synthesize", temperature=0, reasoning=False,
                         format="json", num_ctx=(settings.get("ollama") or {})
                         .get("num_ctx_synthesize", 32_768))
        translated = i18n.translate(CHROME_EN, language, llm, TRANSLATE_PROMPT)
    except Exception as e:
        warning = (f"chrome: no {language} translation of the email labels "
                   f"({type(e).__name__}: {e}) — English used")
        print(f"[chrome] ⚠️ {warning}")
        _MEMO[key] = (CHROME_EN, warning)
        return _MEMO[key]
    i18n.save_cache(cache, translated)
    _MEMO[key] = (translated, "")
    return _MEMO[key]


def _primary(code: str) -> str:
    """The primary subtag of a language code: "fr-fr" → "fr"."""
    return code.split("-", 1)[0]


def _cache_dir(profile: dict):
    """
    Where the translations of this profile's data live. A Claude run (`Paths.data_suffix`)
    gets its own folder, like its database and archive: labels translated by Claude must
    never show in a local digest, nor the reverse (review, 2026-12-03 — CLAUDE.md, "A
    Claude run never touches the local history").
    """
    paths = profile_paths(profile)
    return paths.data_dir / f"i18n{paths.data_suffix}"


def chrome(profile: dict, translate: bool = True) -> dict:
    """The chrome catalog for the profile's digest language (English on any failure)."""
    return chrome_and_warning(profile, translate)[0]


# ── theme labels ─────────────────────────────────────────────────────────────

LABELS_PROMPT = """Translate these short subject labels of a weekly trend newsletter into
{language}. Keep product, model, company and project names, acronyms and numbers as they
are; translate the rest naturally and briefly. Return a JSON object whose keys are the
labels below, copied exactly, and whose values are their translations:
{{"<label as given>": "<translation>", ...}}

{labels}"""


def localized_labels(profile: dict, labels: list[str]) -> tuple[dict, str]:
    """
    {label: label in the digest language} for the theme and family labels shown in the
    count box, and a warning ("" if none). The registry stores labels in English (the
    filter creates them so, and they must stay stable for the counts); a French digest
    showed "RL training for agentic coding models" above French prose. One call for the
    labels not yet translated (filter model, JSON), cached in <data>/i18n/; any failure
    leaves the labels in English. Never raises.
    """
    identity = {label: label for label in labels}
    if not labels or _primary(language_code(profile)) == "en":
        return identity, ""
    try:
        from trendsonar.nodes.synthesize import digest_language
        language = digest_language(profile)
        cache = _cache_dir(profile) / i18n.cache_name(language, "labels")
    except Exception as e:
        return identity, f"chrome: theme labels left in English ({e})"
    known = {}
    try:
        loaded = json.loads(cache.read_text(encoding="utf-8")) if cache.is_file() else {}
        # a corrupt or hand-edited cache is treated as missing, never as "off for good"
        known = {k: v.strip() for k, v in (loaded if isinstance(loaded, dict) else {}).items()
                 if isinstance(k, str) and isinstance(v, str) and v.strip()}
    except (OSError, ValueError):
        known = {}
    missing = [label for label in dict.fromkeys(labels) if label not in known]
    warning = ""
    if missing:
        try:
            from langchain_core.messages import HumanMessage
            from trendsonar.llm import chat_model, clean_json
            # num_ctx as the summaries and the rankings of the same run: the same model at
            # another context size is reloaded (17 GB on the reference card)
            llm = chat_model(profile.get("settings") or {}, "filter", temperature=0,
                             reasoning=False, format="json", num_ctx=16_384)
            prompt = LABELS_PROMPT.format(language=language, labels=json.dumps(
                missing, ensure_ascii=False, indent=1))
            data = json.loads(clean_json(llm.invoke([HumanMessage(content=prompt)]).content))
            # keyed by the ORIGINAL label, exact keys only: a list answered in another
            # order would put each count under another subject's name, for good
            got = {m: data[m].strip() for m in missing
                   if isinstance(data, dict) and isinstance(data.get(m), str)
                   and data[m].strip()}
            if not got:
                raise ValueError("no label translated")
            known.update(got)
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name(cache.name + ".tmp")
            tmp.write_text(json.dumps(known, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(cache)
        except Exception as e:
            warning = (f"chrome: theme labels left in English ({type(e).__name__}: "
                       f"{str(e)[:120]})")
            print(f"[chrome] ⚠️ {warning}")
    return {label: known.get(label, label) for label in labels}, warning
