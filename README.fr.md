<div align="center">

<img src="assets/blackriver-launcher.svg" width="112" alt="Logo BlackRiver Launcher">

# BlackRiver Launcher

**Un centre de contrôle GTK4 pour la stack IA locale BlackRiver.**

Démarrez, arrêtez et surveillez Halogen Flash, DeepRiver Flash, le pool NPU à la
demande, Riverfield / RiverFlash et DeepSeek Harness depuis une seule fenêtre —
derrière une passerelle compatible OpenAI, un serveur MCP et un bail GPU exclusif.

[![Licence : MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![GTK 4](https://img.shields.io/badge/GTK-4-4A86CF.svg)](https://docs.gtk.org/gtk4/)
[![libadwaita 1](https://img.shields.io/badge/libadwaita-1-3584E4.svg)](https://gnome.pages.gitlab.gnome.org/libadwaita/)
[![Plateforme : Linux](https://img.shields.io/badge/plateforme-Linux-FCC624.svg?logo=linux&logoColor=black)](#pr%C3%A9requis)

[English](README.md) · **Français**

</div>

---

## Sommaire

1. [Présentation](#présentation)
2. [Fonctionnalités](#fonctionnalités)
3. [Architecture](#architecture)
4. [Ports](#ports)
5. [Prérequis](#prérequis)
6. [Démarrage rapide](#démarrage-rapide)
7. [Interface](#interface)
8. [Ligne de commande](#ligne-de-commande)
9. [Configuration et état](#configuration-et-état)
10. [Modèle de sécurité et de propriété](#modèle-de-sécurité-et-de-propriété)
11. [Arborescence du dépôt](#arborescence-du-dépôt)
12. [Tests](#tests)
13. [Projets liés](#projets-liés)
14. [Licence](#licence)

## Présentation

BlackRiver Launcher est un opérateur autonome, en interface graphique et en
ligne de commande, pour la stack IA locale BlackRiver. Il vit en dehors de
BlackRiver Workspace et pilote ses propres moteurs sur des ports dédiés : il
peut donc coexister avec une installation Workspace sans partager conteneurs,
répertoires d'état ni ports.

Il est volontairement prudent :

- il n'arrête, ne recharge ou ne retire qu'un moteur qu'il a lui-même démarré
  et enregistré (labels et ID de conteneur, fichier PID et date de démarrage du
  processus) ;
- il ne double jamais un moteur déjà à l'écoute sur un port, et n'arrête jamais
  une instance non possédée sans consentement explicite ;
- il refuse de démarrer un moteur lourd si la marge de RAM / GTT ou la présence
  d'un autre processus GPU rend la coexistence dangereuse ;
- il ne télécharge jamais implicitement de poids de modèle.

## Fonctionnalités

| Capacité | Rôle du launcher |
| --- | --- |
| **Halogen Flash** | Démarre, arrête et inspecte le conteneur Podman possédé (`blackriver-launcher-halogen`, API `8741`). Le catalogue fournit 31 variantes ; le profil de contexte, les slots KV, le cache KV8, la tour vision et le plafond de prefill se règlent depuis la GUI ou la CLI. |
| **DeepRiver Flash** | Pilote `start.sh` / `stop.sh` du dépôt serveur voisin avec une configuration dédiée et des répertoires isolés `state/deepriver/{run,logs,cache}` sur l'API `8092`. Expose les 11 profils publiés par DeepRiver Flash Server. |
| **Pool NPU** | Proxy permanent sur `8742` qui démarre un conteneur worker éphémère sur `/dev/accel/accel0` à chaque requête, avec keep-warm ASR / TTS optionnel, choix de modèle par tâche, 30 préréglages NPU et téléchargements explicites, reprenables et vérifiés par empreinte. |
| **Passerelle unifiée** | Daemon résident sur `8740` : façade `/v1` compatible OpenAI pour Halogen et DeepRiver, avec chargement à la demande, un seul moteur lourd à la fois, file d'attente par modèle, TTL d'inactivité et keep-alives SSE. |
| **Serveur MCP** | Point d'entrée Streamable HTTP sur `http://127.0.0.1:8743/mcp` exposant aux agents les outils NPU, les outils de bail GPU et les outils RiverFlash / Riverfield. |
| **Bail GPU exclusif** | Riverfield / RiverFlash demande le GPU à la passerelle ; les moteurs LLM possédés sont drainés, déchargés et bloqués pendant la durée du bail, puis rechargés à la requête LLM suivante. |
| **Riverfield / RiverFlash** | Démarre ou arrête la stack Freefield possédée, découvre les workflows, soumet des rendus sous bail GPU, recherche et inspecte des médias, assemble des séquences sans GPU, et ouvre le studio, la console, ComfyUI ou le MCP. |
| **DeepSeek Harness (DSH)** | Démarre et arrête l'interface web DSH sur `3080`, capture l'URL et le jeton générés, l'ouvre dans le navigateur et met le dépôt à jour (`git pull --ff-only` puis `pnpm install`). |
| **Garde-fous** | Contrôle des marges RAM / GTT, inspection des processus GPU via KFD, vérification de propriété, détection des ports réservés et confirmations claires avant toute action destructive ou longue. |

## Architecture

```text
                     ┌──────────────────────────────────────────────┐
   Bureau / CLI ────▶│ brlauncher_core                              │
   (brlauncher_gui,  │ config · catalog · guards · ownership ·      │
    brlauncher)      │ reserved ports · state files                 │
                     └───┬──────────────────┬───────────────────┬───┘
                         │                  │                   │
              ┌──────────▼───────┐  ┌───────▼────────┐  ┌───────▼─────────────────┐
              │ Halogen Flash    │  │ DeepRiver      │  │ Riverfield / RiverFlash │
              │ podman · :8741   │  │ start.sh :8092 │  │ stack Freefield · :3100 │
              └──────────┬───────┘  └───────┬────────┘  └───────────┬─────────────┘
                         │                  │                       │ bail GPU
                         ▼                  ▼                       ▼
              ┌──────────────────────────────────────────────────────────────┐
              │ Daemon passerelle (brlauncher_gateway.py)                     │
              │   :8740  /v1 compatible OpenAI · /health · bail GPU           │
              │   :8742  proxy NPU à la demande (brlauncher_npu.py)           │
              │   :8743  serveur MCP, Streamable HTTP (brlauncher_mcp.py)     │
              └──────────────────────────────────────────────────────────────┘

              Harness DSH · node :3080 — service web indépendant, sans bail GPU
              (brlauncher_harness.py)
```

- `brlauncher_core.py` porte la configuration, les catalogues, les garde-fous,
  les enregistrements de propriété et le cycle de vie Halogen, DeepRiver et des
  commandes utilitaires.
- `brlauncher_gui.py` est un client GTK 4 / libadwaita. Les opérations
  s'exécutent dans des threads de travail et la fenêtre actualise l'état toutes
  les 8 secondes.
- `brlauncher_gateway.py` est le daemon résident partagé par tous les moteurs.
  Il sérialise l'accès au GPU, charge le modèle demandé à la demande et fait
  respecter le bail GPU exclusif.
- `brlauncher_npu.py`, `brlauncher_mcp.py`, `brlauncher_riverflash.py` et
  `brlauncher_harness.py` s'appuient sur le même cœur et le même répertoire
  d'état ; aucune logique de cycle de vie n'est dupliquée.

## Ports

| Port | Service | Périmètre |
| --- | --- | --- |
| `8740` | Passerelle LLM : `/v1`, `/health`, `/lease`, `/riverfield/admission` | Daemon du launcher |
| `8742` | Proxy du pool NPU : `/v1` | Daemon du launcher |
| `8743` | Serveur MCP : `/mcp` | Daemon du launcher |
| `8741` | API Halogen Flash | Conteneur Podman possédé par le launcher |
| `8092` | API DeepRiver Flash | Processus serveur possédé par le launcher |
| `3080` | Interface web DeepSeek Harness | DSH (instance possédée ou externe détectée) |
| `3100`, `8000`, `8790`, `3000` | Studio, backend, console et MCP Riverfield (installation de référence) | Stack Freefield ; ports lus dans son `.env` / `ports.env` |

Les ports `8731` (Halogen Workspace) et `8091` (DeepRiver Workspace) sont
réservés à BlackRiver Workspace et ne sont jamais utilisés par le launcher.

## Prérequis

- **Linux** avec **Python 3.10+** (testé avec Python 3.14) et `git`.
- **GTK 4** et **libadwaita 1** via PyGObject (`python3-gi`) pour la fenêtre.
  La CLI fonctionne sans affichage.
- **Podman 5** pour le conteneur Halogen Flash et le conteneur worker NPU.
- **Node.js 24+** et **pnpm** pour DeepSeek Harness, y compris l'action de
  mise à jour. Lancé depuis le bureau, le launcher résout `node` et `pnpm`
  depuis son `PATH` ou depuis `~/.bashrc` (installations nvm comprises).
- Une machine **AMD Strix Halo (`gfx1151`)** avec ROCm pour l'inférence réelle,
  ainsi que les dépôts voisins et les poids de modèle requis par ces moteurs.
  Aucun poids, aucune image de conteneur ni binaire n'est fourni dans ce dépôt,
  et le launcher n'en télécharge pas sans action explicite.

Emplacements par défaut attendus par la configuration par défaut :

| Projet voisin | Chemin par défaut | Utilisation |
| --- | --- | --- |
| DeepRiver Flash Server | `~/BlackRiver-DeepRiver-Flash-Server` | Profils DeepRiver, `start.sh` / `stop.sh` |
| Modèles BlackRiver Halogen | `~/BlackRiver-Halogen/models` | Volume de modèles Halogen (monté en lecture seule) |
| Riverfield / Freefield | `~/freefield` | Stack Riverfield et point d'entrée MCP |
| DeepSeek Harness | `~/deepseek-harness` | Interface web DSH et mise à jour |

Tous ces chemins se modifient dans `config/launcher.json`.

## Démarrage rapide

Aucune compilation ni installation de paquet n'est nécessaire : le launcher
s'exécute directement depuis son dépôt.

```bash
git clone https://github.com/BlackRiver-AI/blackriver-launcher.git ~/BlackRiver-Launcher
cd ~/BlackRiver-Launcher

./brlauncher status      # ressources de l'hôte, moteurs, garde-fous et processus GPU actifs
./brlauncher list        # variantes Halogen et profils DeepRiver
./brlauncher gui         # fenêtre GTK 4
```

`config/launcher.json` est facultatif : les valeurs par défaut viennent de
`brlauncher_core.default_config()`, et la GUI écrit le fichier à la première
modification. `config/deepriver.launcher.env` fournit un profil DeepRiver dédié
dont les chemins absolus visent l'arborescence `~/BlackRiver-Launcher` et
`~/BlackRiver-DeepRiver-Flash-Server` ; adaptez-le si vos dépôts sont ailleurs.

Entrée de bureau facultative :

```bash
mkdir -p ~/.local/share/applications ~/.local/share/icons/hicolor/scalable/apps
sed "s|/home/zardoz/BlackRiver-Launcher|$HOME/BlackRiver-Launcher|g" \
  packaging/blackriver-launcher.desktop \
  > ~/.local/share/applications/blackriver-launcher.desktop
cp assets/blackriver-launcher.svg \
  ~/.local/share/icons/hicolor/scalable/apps/ai.blackriver.Launcher.svg
```

## Interface

La fenêtre est une application GTK 4 / libadwaita (`ai.blackriver.Launcher`)
dont l'interface est en français :

| Onglet | Contenu |
| --- | --- |
| **Halogen Flash** | Liste des variantes, options de lancement (contexte, slots, KV8, vision, plafond de prefill), estimation des ressources, démarrage / arrêt et journaux. |
| **DeepRiver Flash** | Liste des profils, disponibilité, démarrage / arrêt et journaux. |
| **Modèles NPU** | Catalogue NPU, préparation locale, modèles cochés, choix par tâche, keep-warm et téléchargements explicites. |
| **Riverfield** | État de la stack possédée, liens studio / console, TTL keep-warm, état des rendus et inventaire des workflows. |
| **Harness DSH** | État et URL de DSH, boutons démarrer / arrêter / ouvrir, action de mise à jour et journal de sortie. |
| **Gateway / NPU** | État du daemon (LLM, NPU, MCP, bail GPU), inventaire des modèles et commandes du bail. |

Les actions destructives ou longues (arrêt d'un moteur, mise à jour de DSH)
demandent d'abord une confirmation et affichent leur sortie dans la page.

## Ligne de commande

```text
./brlauncher gui                      ouvrir la fenêtre GTK 4
./brlauncher status                   ressources, moteurs, garde-fous et processus GPU
./brlauncher guard                    vérifier les blocages de démarrage
./brlauncher list                     lister les variantes Halogen et les profils DeepRiver
./brlauncher dsh-models               afficher le bloc providers DSH généré (JSON)

./brlauncher halogen   {list,status,start,stop,logs}
./brlauncher deepriver {list,status,start,stop,logs}

./brlauncher gateway   {serve,start,stop,status,models,lease}
./brlauncher npu       {models,status,configure,download}
./brlauncher riverfield {status,start,stop,configure,open,workflows,render,job,media-search,media-inspect,assemble}
./brlauncher riverflash …             alias de riverfield
```

Exemples courants :

```bash
./brlauncher status --json
./brlauncher halogen start <variante> --dry-run       # plan, estimation et blocages seulement
./brlauncher halogen start <variante> --context 1m --kv8 --yes
./brlauncher deepriver start flash --yes
./brlauncher gateway start                            # daemon résident en arrière-plan
./brlauncher gateway status --json
./brlauncher gateway lease status
./brlauncher npu models
./brlauncher npu download <modele> --yes              # téléchargement explicite des poids
./brlauncher riverfield status --apps
./brlauncher riverfield start
./brlauncher riverflash render --workflow-id <id> --prompt "…" --wait
./brlauncher riverflash job <job_id> --json
./brlauncher riverfield stop --yes
```

Les opérations qui arrêtent ou remplacent quelque chose demandent une
confirmation, ou `--yes` en usage non interactif. La plupart des commandes
d'inspection acceptent `--json`.

## Configuration et état

`config/launcher.json` est fusionné en profondeur par-dessus les valeurs par
défaut intégrées. Ses sections :

| Section | Contenu |
| --- | --- |
| `halogen` | Nom du conteneur, port API (`8741`), profil de contexte, slots KV, KV8, vision, plafond de prefill, dossier de cache de prompt, délai d'arrêt. |
| `deepriver` | Dépôt serveur, fichier de configuration dédié, hôte, port (`8092`), délai d'arrêt. |
| `guards` | Marges de RAM et de GTT requises (GiB) avant de démarrer un moteur lourd. |
| `gateway` | Hôte d'écoute, port passerelle (`8740`), port MCP (`8743`), TTL d'inactivité, délais de file et de bail, démarrage automatique, fournisseurs par défaut. |
| `npu` | Activation, nom du conteneur worker, port proxy (`8742`), dossier de modèles, image, modèles cochés, liste keep-warm et TTL. |
| `riverflash` | Dossier Freefield, URL MCP, workflow par défaut, délais, keep-warm et arrêt après rendu. |
| `harness` | Dépôt DSH, port (`3080`), délais de démarrage et d'arrêt. |

Les fichiers d'exécution vivent sous `state/`, ignoré par git : fichiers PID et
URL, journaux de la passerelle et du harness, enregistrements de jobs
RiverFlash et répertoires isolés DeepRiver `run/`, `logs/` et `cache/`.

Variables d'environnement :

| Variable | Effet |
| --- | --- |
| `BRLAUNCHER_HOME` | Déplace la racine du launcher (où sont lus `config/`, `catalog/` et `state/`). |
| `BRLAUNCHER_HALOGEN_MODEL_DIR` | Remplace le répertoire des modèles Halogen. |
| `BRLAUNCHER_GUI_SMOKE_MS` | Lance la GUI en mode smoke non unique pendant la durée indiquée, affiche `GUI_SMOKE_OK …` puis quitte. |
| `BRLAUNCHER_GUI_NON_UNIQUE` | Autorise une seconde instance de la GUI (tests). |
| `BRLAUNCHER_LOG_STDERR` | Copie aussi les journaux du daemon passerelle sur stderr (en plus de `state/gateway.log`). |

## Modèle de sécurité et de propriété

- **La propriété précède l'action.** Un processus ou un conteneur n'est
  considéré comme possédé que si son identité enregistrée correspond :
  labels, nom et ID pour les conteneurs ; PID et date de démarrage noyau pour
  les processus, avec vérification de la ligne de commande avant tout arrêt.
- **Aucune appropriation.** Un moteur déjà présent sur un port géré — instance
  DSH, stack Riverfield, conteneur ou processus GPU — est signalé et laissé
  intact. Arrêter une instance externe exige un consentement explicite.
- **Un seul moteur lourd à la fois.** Avant tout démarrage Halogen ou
  DeepRiver, le launcher compare la RAM et la GTT libres à la marge configurée,
  inspecte les processus GPU KFD et refuse une coexistence dangereuse.
- **Bail GPU exclusif.** Riverfield et RiverFlash acquièrent le bail via la
  passerelle (`/riverfield/admission`). Les moteurs LLM possédés sont drainés
  et déchargés ; le bail est détenu tant que la stack a besoin du GPU et libéré
  à l'arrêt, puis la requête LLM suivante recharge le modèle à la demande.
- **Aucun téléchargement implicite.** Les poids NPU ne sont récupérés que via
  `npu download` ou l'action confirmée correspondante dans la GUI. Le launcher
  ne télécharge jamais seul de poids LLM, d'image de conteneur ou de binaire.
- **Mises à jour DSH explicites.** L'action de mise à jour arrête d'abord DSH
  (avec confirmation), exécute `git pull --ff-only` puis `pnpm install`, et
  laisse DSH arrêté. Les données utilisateur de `~/.dsh` sont hors du dépôt et
  préservées.

## Arborescence du dépôt

```text
brlauncher                  point d'entrée CLI (argparse)
brlauncher_core.py          configuration, catalogue, garde-fous, propriété, cycle de vie
brlauncher_gui.py           interface GTK 4 / libadwaita
brlauncher_gateway.py       daemon résident : passerelle compatible OpenAI, bail GPU
brlauncher_npu.py           pool NPU à la demande et proxy
brlauncher_mcp.py           serveur MCP (Streamable HTTP)
brlauncher_riverflash.py    intégration Riverfield / RiverFlash
brlauncher_harness.py       cycle de vie et mise à jour de DeepSeek Harness
catalog/
  halogen-variants.json     catalogue des variantes Halogen Flash
  npu-models.json           préréglages des modèles NPU
config/
  deepriver.launcher.env    profil DeepRiver dédié (état et port isolés)
assets/
  blackriver-launcher.svg   icône de l'application
packaging/
  blackriver-launcher.desktop
tests/
  test_brlauncher.py        suite unitaire ; aucun GPU ni moteur lourd requis
```

## Tests

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
```

La suite unitaire couvre le cœur, la CLI, la passerelle, le NPU, le MCP et
RiverFlash avec des doubles et des mocks ; elle ne démarre ni conteneur ni
moteur d'inférence. Au moment de la rédaction, elle compte 66 tests et s'exécute
en une quinzaine de secondes.

Test de fumée de la GUI (nécessite un affichage ; construit toutes les pages,
exécute un cycle de rafraîchissement, affiche `GUI_SMOKE_OK …` puis quitte) :

```bash
BRLAUNCHER_GUI_SMOKE_MS=12000 python3 brlauncher_gui.py
```

L'exploitation réelle des moteurs dépend en plus de la présence locale des
dépôts voisins, des poids de modèle, des images de conteneur et des pilotes GPU.

## Projets liés

- [BlackRiver-AI/DeepRiver-Flash-Server](https://github.com/BlackRiver-AI/DeepRiver-Flash-Server) — serveur d'inférence local DeepSeek V4.1 Flash pour AMD Strix Halo.
- [BlackRiver-AI/RiverFlash](https://github.com/BlackRiver-AI/RiverFlash) — moteur d'inférence multimédia natif C++20/HIP pour `gfx1151`.
- [deepseek-ai/deepseek-harness](https://github.com/deepseek-ai/deepseek-harness) — DeepSeek Harness (DSH), l'interface web gérée par l'onglet Harness.
- [ai-joe-git/riverfield](https://github.com/ai-joe-git/riverfield) — stack Riverfield / Freefield utilisée pour les rendus RiverFlash et les outils média.

## Licence

[MIT](LICENSE) © 2026 BlackRiver.
