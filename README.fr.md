<div align="center">

<img src="assets/blackriver-launcher.svg" width="112" alt="Logo BlackRiver Launcher">

# BlackRiver Launcher

**Un centre de contrôle GTK4 pour la stack IA locale BlackRiver.**

Démarrez, arrêtez et surveillez Halogen Flash, DeepRiver Flash, le pool NPU à la
demande, Riverfield / RiverFlash et DeepSeek Harness depuis une seule fenêtre —
derrière une passerelle compatible OpenAI, un serveur MCP et un bail GPU exclusif.

[![Licence : MIT](assets/badges/license.svg)](LICENSE)
[![Python 3.10+](assets/badges/python.svg)](https://www.python.org/)
[![GTK 4](assets/badges/gtk4.svg)](https://docs.gtk.org/gtk4/)
[![libadwaita 1](assets/badges/libadwaita.svg)](https://gnome.pages.gitlab.gnome.org/libadwaita/)
[![Plateforme : Linux](assets/badges/platform-linux.svg)](#pr%C3%A9requis)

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
- il ne télécharge jamais implicitement de poids de modèle, d'image de
  conteneur ou de binaire ; tout téléchargement passe par une action explicite
  et confirmée.

## Fonctionnalités

| Capacité | Rôle du launcher |
| --- | --- |
| **Halogen Flash** | Démarre, arrête et inspecte le conteneur Podman possédé (`blackriver-launcher-halogen`, API `8741`). Le catalogue fournit 33 variantes ; le profil de contexte, les slots KV, le cache KV8, la tour vision et le plafond de prefill se règlent depuis la GUI ou la CLI (les presets Loom imposent leur propre capacité). Pour SelfSynth et VQ13, un preset Loom dérivé à 1 048 576 tokens est matérialisé au démarrage sans modifier le bundle épinglé. La page propose aussi les boutons **Vérifier la mise à jour** / **Mettre à jour l'image** (et les commandes CLI `halogen check-update` / `halogen update`) qui comparent les tags du runtime et ne téléchargent une image plus récente qu'après confirmation explicite, sans arrêter le conteneur actif ni toucher aux poids. Une action explicite **Télécharger les fichiers manquants** (et `halogen download <variante> [--dry-run] [--yes]`) récupère les fichiers du bundle épinglé après confirmation, avec reprise, vérification taille/SHA-256, reçus `.verified.json`, progression et annulation ; les conflits existants ne sont jamais écrasés. Les 26 variantes en bundle épinglé, dont SelfSynth, passent par ce téléchargement explicite ; les 7 variantes historiques sans bundle signalent le téléchargement comme non supporté. |
| **DeepRiver Flash** | Pilote `start.sh` / `stop.sh` du dépôt serveur voisin avec une configuration dédiée et des répertoires isolés `state/deepriver/{run,logs,cache}` sur l'API `8092`. Expose les 11 profils publiés par DeepRiver Flash Server. |
| **Gufo** | Démarre, arrête et inspecte le conteneur Podman possédé (`blackriver-launcher-gufo`, API `8744`) avec l'image officielle `ghcr.io/gufo-org/toolboxes/gufo-runtime:0.46.0`. Le catalogue fournit 22 presets Gufo officiels (texte, embedding, ASR, TTS, image, vidéo, décision, rerank, audio-generation) plus un preset omni MiniCPM-o 5.5 Uncensored séparé sur l'API `8745` qui exige `llama-omni-server` (llama.cpp-omni). Les téléchargements explicites utilisent le même chemin de reprise/SHA-256/reçus `.verified.json` que Halogen ; les mises à jour d'image demandent une confirmation et ne arrêtent jamais le conteneur actif ni ne modifient les poids. |
| **Pool NPU** | Proxy permanent sur `8742` qui démarre un conteneur worker éphémère sur `/dev/accel/accel0` à chaque requête, avec keep-warm ASR / TTS optionnel, choix de modèle par tâche, 30 préréglages NPU et téléchargements explicites, reprenables et vérifiés par empreinte. |
| **Passerelle unifiée** | Daemon résident sur `8740` : façade `/v1` compatible OpenAI pour Halogen et DeepRiver, avec chargement à la demande, un seul moteur lourd à la fois, file d'attente par modèle, TTL d'inactivité et keep-alives SSE. |
| **Serveur MCP** | Point d'entrée Streamable HTTP sur `http://127.0.0.1:8743/mcp` exposant aux agents les outils NPU, les outils de bail GPU et les outils RiverFlash / Riverfield. |
| **Bail GPU exclusif** | Riverfield / RiverFlash demande le GPU à la passerelle ; les moteurs LLM possédés sont drainés, déchargés et bloqués pendant la durée du bail, puis rechargés à la requête LLM suivante. |
| **Riverfield / RiverFlash** | Démarre ou arrête la stack Freefield possédée, découvre les workflows, soumet des rendus sous bail GPU, recherche et inspecte des médias, assemble des séquences sans GPU, et ouvre le studio, la console, ComfyUI ou le MCP. |
| **DeepSeek Harness (DSH)** | Démarre et arrête l'interface web DSH sur `3080`, capture l'URL et le jeton générés, l'ouvre dans le navigateur et met le dépôt à jour (`git pull --ff-only` puis `pnpm install`). |
| **Garde-fous** | Contrôle des marges RAM / GTT, inspection des processus GPU via KFD, vérification de propriété, détection des ports réservés et confirmations claires avant toute action destructive ou longue. |

### Notes sur le catalogue

- **Nouvelle variante Loom** `deepseek-v41-flash-loom` (DeepSeek-V4.1-Flash-1214 VQ13-VQ12) : 25 fichiers épinglés (16 fichiers programme/tokenizer de `peonist-ai/textiles@3d2d8d0` et 9 poids Hugging Face à la révision `f0558538`), Loom 0.3.0, Halogen **0.24.2+**. Les poids bruts occupent 294,15 GiB sur disque (deux tables Engram de 94,4 GiB restent « disk-backed ») ; l'amont documente environ 107,98 GB résidents avec MTP dans le pool standard de 110 GB, soit 100,56 GiB convertis par le launcher. Le `model.json` épinglé déclare le preset `chat` à 65 536 tokens ; le catalogue applique `loomPresetOverride` pour un contexte de **1 048 576 tokens**, une capacité de prefill 2 048, une sortie max 8 192, 4 voies, le cache préfixe 2 et le brouillon 5 dans un `model.json` dérivé (répertoire déterministe `...-preset-ctx1048576-…` sous `presets/`, liens symboliques relatifs vers les autres entrées, reçus exclus). Les 25 fichiers source et leurs reçus `.verified.json` restent intacts ; le paquet dérivé n'est matérialisé qu'au démarrage, après les gardes. Les budgets 1M sont 1,60 GiB d'arène KV + 1,36 GiB de travail/hôte, dérivés de `storage.loom`/`prepare.loom` et de sondes sur paquet stub ; l'estimation totale est 103,52 GiB avant la marge RAM de 4 GiB. Aucune inférence 1M réelle n'a été mesurée ; l'amont documente le preset source à 65 536 et la vitesse/qualité locales ne sont pas qualifiées.
- **Variantes NemoChonk Loom mises à jour** (`nemochonk-loom-4slot`, `nemochonk-loom-1slot`) : épinglées sur la révision Hugging Face abliterated `b46a5dc6` et sur le programme `textiles` compatible de la **pull request ouverte #63** (commit `15cab78a`, pas encore fusionnée dans `main`), 72 fichiers, Loom 0.3.0, Halogen **0.24.2+**. Les poids réels totalisent 61,01 GiB dont 3,11 GiB de vision Pixtral (18 poids texte : 57,90 GiB) ; les tailles annoncées par le README amont sont contradictoires. Les deux presets partagent un seul dossier ; le preset 1 slot n'est conservé que pour compatibilité/tests explicites car le mode Loom natif 0.24.2+ exige au moins 2 slots et refuse les requêtes chat à 1 slot (HTTP 400).
- **Provenance de l'asset** : le `model.json` patché de NemoChonk est fourni dans `assets/halogen-assets/nemochonk-loom-b46a5dc6-model.json` et correspond à la taille/SHA-256 du catalogue. Le launcher ne télécharge les fichiers d'un bundle que par une action explicite et confirmée (`halogen download` ou le bouton GUI) ; une variante n'est lançable que si tous les `bundleFiles` sont présents dans le répertoire des modèles avec les reçus `.verified.json` correspondants. Les 7 variantes historiques non-bundle n'ont pas de `bundleFiles` épinglé et signalent le téléchargement comme non supporté.
- **Variante Loom SelfSynth désormais en bundle** (`selfsynth-halogen-loom`) : SelfSynth-V4 + W4-N16K16 v2 + DSpark MTP fusionné, épinglée sur la révision Hugging Face `a5dd142ff2147f9f6be6c46712a6d1ba30030b89` (9 `parameter/*.safetensors`, 308 841 999 048 octets / 287,63 GiB sur disque, dont deux tables Engram d'environ 94,4 GiB « disk-backed » ; l'ancien `mtp.safetensors` n'est plus référencé) et sur 16 fichiers programme/tokenizer/modèle du commit `d24fd8735f5f7b64f29ab73728f6b1b3b77d05c2` de `peonist-ai/textiles`, sur la **branche non fusionnée `feat/deepseek-v41-flash-selfsynth-w4n16k16`**. Au moment de la vérification, le README HF amont pointait encore vers `textiles/main`, dont le paquet DeepSeek-V4.1-Flash reste le programme VQ13-VQ12 incompatible. Le bundle compte 25 fichiers épinglés, Loom 0.3.0, Halogen **0.26.0+** (testé en amont sur l'image standard 0.26.0), 4 voies Loom, et le `model.json` source déclare le preset `chat` à 65 536 tokens. Le catalogue applique `loomPresetOverride` (contexte **1 048 576**, capacité de prefill 2 048, sortie max 8 192, 4 voies, cache préfixe 2, brouillon 5) dans un `model.json` dérivé et des liens symboliques relatifs sous `presets/` ; le paquet dérivé n'est matérialisé qu'au démarrage, après les gardes, sans modifier les 25 fichiers épinglés ni leurs reçus `.verified.json`. L'amont documente environ 106,08 GB résidents (98,83 GB MoE + 3,95 GB dense + 0,75 GB IO + 2,55 GB DSpark MTP) dans le pool standard de 110 GB. Le launcher convertit ce chiffre en 98,80 GiB (106 083 958 456 octets dans ses 7 fichiers de poids résidents) et budgète la disposition à 1 048 576 tokens à 1,60 GiB d'arène KV + 0,14 GiB de travail/hôte, soit 100,54 GiB estimés au total ; sur une machine de 128 GiB avec environ 109,6 GiB disponibles, le garde-fou RAM de 4 GiB ne bloque donc plus le démarrage. Les budgets 1M proviennent de `storage.loom`/`prepare.loom` et de sondes sur paquet stub ; aucune inférence 1M réelle ni performance locale ne sont mesurées par ce dépôt, et l'entrée dépend d'une branche amont non fusionnée tant qu'elle n'est pas fusionnée ou republiée. **NPU** : le fichier officiel `docs/NPU.md` au tag `v0.27.0` liste les mêmes 19 modèles NPU déjà couverts par le catalogue local de 30 préréglages (aucun nouveau modèle NPU officiel ajouté).
- **Provider Gufo (v0.46.0)** : la release officielle `gufo-org/gufo` `v0.46.0` (commit `bfb658d4…`) est épinglée dans `catalog/gufo-variants.json` avec 22 presets modèles officiels et des listes de fichiers Hugging Face exactes (taille + SHA-256 + révision). Le preset MiniCPM-o 5.5 Uncensored Q4_K_M est un preset omni séparé : il télécharge le GGUF de langue plus `audio/`, `tts/`, `token2wav-gguf/`, `vision/` et le projecteur, et exige `llama-omni-server` (llama.cpp-omni commit `de250a94…`) car Gufo 0.46.0 ne supporte pas nativement `qwen35moe`. Le serveur omni détecte automatiquement les fichiers composants depuis le répertoire du modèle. L'image Gufo est téléchargée explicitement avec `gufo update --yes` ; le conteneur actif et les poids ne sont jamais arrêtés ou modifiés par une mise à jour d'image.
- La vitesse et la qualité locales des nouveaux paquets communautaires ne sont pas nouvellement mesurées par ce dépôt.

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
- `brlauncher_gufo.py` porte le provider Gufo : catalogue, téléchargements,
  lancement, état, mise à jour d'image et modèles DSH.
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
| `8744` | API Gufo | Conteneur Podman possédé par le launcher |
| `8745` | API omni Gufo (MiniCPM) | Processus local ou conteneur possédé par le launcher |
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
| Modèles Gufo | `~/BlackRiver-Halogen/models/gufo` | Volume de modèles Gufo (monté en lecture seule) |
| Riverfield / Freefield | `~/freefield` | Stack Riverfield et point d'entrée MCP |
| DeepSeek Harness | `~/deepseek-harness` | Interface web DSH et mise à jour |

Tous ces chemins se modifient dans `config/launcher.json`. Le preset omni
MiniCPM exige également `llama-omni-server` (llama.cpp-omni) compilé depuis le
commit `de250a94…` ; il n'est pas fourni et n'est pas téléchargé implicitement.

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
| **Halogen Flash** | Liste des variantes, options de lancement (contexte, slots, KV8, vision, capacité/plafond de prefill), estimation des ressources, démarrage / arrêt, journaux, boutons de mise à jour de l'image runtime (vérifier / télécharger avec confirmation) et bouton explicite de téléchargement des poids manquants avec progression et annulation. SelfSynth utilise le même téléchargement explicite et épinglé ; les variantes Loom affichent la capacité de prefill et la sortie max du preset. |
| **DeepRiver Flash** | Liste des profils, disponibilité, démarrage / arrêt et journaux. |
| **Modèles NPU** | Catalogue NPU, préparation locale, modèles cochés, choix par tâche, keep-warm et téléchargements explicites. |
| **Riverfield** | État de la stack possédée, liens studio / console, TTL keep-warm, état des rendus et inventaire des workflows. |
| **Harness DSH** | État et URL de DSH, boutons démarrer / arrêter / ouvrir, action de mise à jour et journal de sortie. |
| **Gateway / NPU** | État du daemon (LLM, NPU, MCP, bail GPU), inventaire des modèles et commandes du bail. |

Les actions destructives ou longues (arrêt d'un moteur, mise à jour de DSH,
téléchargement d'une nouvelle image runtime Halogen, téléchargement des poids
Halogen manquants) demandent d'abord une confirmation et affichent leur
progression ou leur sortie dans la page. Une mise à jour d'image Halogen
n'arrête ni ne redémarre le conteneur actif et ne modifie jamais les poids des
modèles. Le téléchargement des poids Halogen est explicite, reprenable, vérifié
par taille et SHA-256 avant publication atomique, et refuse d'écraser un
conflit.

## Ligne de commande

```text
./brlauncher gui                      ouvrir la fenêtre GTK 4
./brlauncher status                   ressources, moteurs, garde-fous et processus GPU
./brlauncher guard                    vérifier les blocages de démarrage
./brlauncher list                     lister les variantes Halogen, les profils DeepRiver et les presets Gufo
./brlauncher dsh-models               afficher le bloc providers DSH généré (JSON)

./brlauncher halogen   {list,status,start,stop,logs,check-update,update,download}
./brlauncher deepriver {list,status,start,stop,logs}
./brlauncher gufo      {list,status,start,stop,logs,download,check-update,update,omni-start,omni-stop,omni-logs}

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
./brlauncher halogen check-update                     # comparaison des tags, lecture seule
./brlauncher halogen update --dry-run                 # afficher l'image cible et si un pull est requis
./brlauncher halogen update --yes                     # podman pull explicite et confirmé de l'image runtime
./brlauncher halogen download <variante> --dry-run    # afficher fichiers manquants, sources et conflits (sans réseau)
./brlauncher halogen download <variante> --yes        # téléchargement explicite et confirmé, reprise + SHA-256
./brlauncher deepriver start flash --yes
./brlauncher gufo list                                # presets Gufo officiels + MiniCPM omni
./brlauncher gufo download deepseek41 --dry-run       # afficher fichiers manquants, sources et conflits
./brlauncher gufo start deepseek41 --yes              # démarrage explicite et confirmé du conteneur Gufo
./brlauncher gufo omni-start --yes                    # preset omni MiniCPM (exige llama-omni-server)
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
| `gufo` | Nom du conteneur, port API (`8744`), dépôt/image (`0.46.0`), dossier de modèles, contexte/sessions, cache, vision/speculative, binaire/image omni/port (`8745`). |
| `guards` | Marges de RAM et de GTT requises (GiB) avant de démarrer un moteur lourd. |
| `gateway` | Hôte d'écoute, port passerelle (`8740`), port MCP (`8743`), TTL d'inactivité, délais de file et de bail, démarrage automatique, fournisseurs par défaut. |
| `npu` | Activation, nom du conteneur worker, port proxy (`8742`), dossier de modèles, image, modèles cochés, liste keep-warm et TTL. |
| `riverflash` | Dossier Freefield, URL MCP, workflow par défaut, délais, keep-warm et arrêt après rendu. |
| `harness` | Dépôt DSH, port (`3080`), délais de démarrage et d'arrêt. |

Les fichiers d'exécution vivent sous `state/`, ignoré par git : fichiers PID et
URL, journaux de la passerelle et du harness, enregistrements de jobs
RiverFlash et répertoires isolés DeepRiver `run/`, `logs/` et `cache/`. Les
mises à jour du runtime Halogen enregistrent l'`imageVersion` choisie dans
`state/halogen-runtime.json` et ajoutent les événements de pull/mise à jour à
`state/halogen-update.log`. Les mises à jour du runtime Gufo enregistrent
l'`imageVersion` choisie dans `state/gufo-runtime.json` et ajoutent les
événements de pull/mise à jour à `state/gufo-update.log` ; le conteneur Gufo
possédé et le processus omni sont enregistrés dans `state/gufo.json` et
`state/gufo-omni.json`.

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
- **Propriété Gufo.** Le conteneur Gufo et le processus omni ne sont possédés
  que si leur identité enregistrée correspond ; les conteneurs ou processus non
  possédés ne sont jamais arrêtés.
- **Un seul moteur lourd à la fois.** Avant tout démarrage Halogen ou
  DeepRiver, le launcher compare la RAM et la GTT libres à la marge configurée,
  inspecte les processus GPU KFD et refuse une coexistence dangereuse.
- **Bail GPU exclusif.** Riverfield et RiverFlash acquièrent le bail via la
  passerelle (`/riverfield/admission`). Les moteurs LLM possédés sont drainés
  et déchargés ; le bail est détenu tant que la stack a besoin du GPU et libéré
  à l'arrêt, puis la requête LLM suivante recharge le modèle à la demande.
- **Aucun téléchargement implicite.** Les poids NPU ne sont récupérés que via
  `npu download` ou l'action confirmée correspondante dans la GUI. Les poids
  Halogen ne sont récupérés que via `halogen download` ou le bouton GUI
  confirmé, avec `--dry-run` disponible et vérification par reprise/SHA-256 ;
  les variantes non lançables ou sans bundle n'exposent aucun plan de
  téléchargement. Le launcher ne télécharge jamais seul de poids LLM, d'image
  de conteneur ou de binaire. La mise à jour du runtime Halogen vérifie les
  tags en lecture seule ; un `podman pull` n'a lieu qu'après confirmation GUI
  ou `--yes`, sans jamais arrêter/redémarrer le conteneur actif ni toucher au
  répertoire des poids.
- **Mises à jour DSH explicites.** L'action de mise à jour arrête d'abord DSH
  (avec confirmation), exécute `git pull --ff-only` puis `pnpm install`, et
  laisse DSH arrêté. Les données utilisateur de `~/.dsh` sont hors du dépôt et
  préservées.

## Arborescence du dépôt

```text
brlauncher                  point d'entrée CLI (argparse)
brlauncher_core.py          configuration, catalogue, garde-fous, propriété, cycle de vie
brlauncher_gufo.py          provider Gufo : catalogue, téléchargements, lancement, état, mise à jour, DSH
brlauncher_gui.py           interface GTK 4 / libadwaita
brlauncher_gateway.py       daemon résident : passerelle compatible OpenAI, bail GPU
brlauncher_npu.py           pool NPU à la demande et proxy
brlauncher_mcp.py           serveur MCP (Streamable HTTP)
brlauncher_riverflash.py    intégration Riverfield / RiverFlash
brlauncher_harness.py       cycle de vie et mise à jour de DeepSeek Harness
catalog/
  halogen-variants.json     catalogue des variantes Halogen Flash (33 variantes)
  gufo-variants.json        presets Gufo v0.46.0 officiels + preset omni MiniCPM
  npu-models.json           préréglages des modèles NPU
config/
  deepriver.launcher.env    profil DeepRiver dédié (état et port isolés)
assets/
  blackriver-launcher.svg   icône de l'application
  badges/                   badges locaux du README (aucun service d'images externe)
  halogen-assets/           asset model.json patché épinglé pour NemoChonk Loom
packaging/
  blackriver-launcher.desktop
tests/
  test_brlauncher.py        suite unitaire ; aucun GPU ni moteur lourd requis
```

## Tests

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
```

La suite unitaire couvre le cœur, la CLI, la passerelle, le NPU, le MCP,
RiverFlash et Gufo avec des doubles et des mocks ; elle ne démarre ni conteneur
ni moteur d'inférence. Au moment de la rédaction, elle compte 97 tests et
s'exécute en une quinzaine de secondes. Le test de fumée de la GUI affiche
`gufo_rows=23` en plus des compteurs Halogen et DeepRiver existants.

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
