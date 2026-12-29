#!/usr/bin/python3
"""BlackRiver Launcher — gestion du harness DSH (DeepSeek Harness, interface web).

DSH est un serveur web autonome (port 3080 par défaut) qui ne prend aucun bail GPU et
n'interfère donc pas avec les moteurs Halogen / DeepRiver / Riverfield. Le launcher le
gère comme un service simple :

- démarrage : process `node` direct (équivalent de `pnpm dsh web`, sans l'avertissement
  d'engine pnpm), détaché de la session GUI, journal dans ``state/harness.log`` ; le
  PATH de l'enfant est préfixé des répertoires node/pnpm résolus par le launcher, car
  une session de bureau n'a pas nvm dans son PATH alors que DSH lance lui-même pnpm
  (installateur de plugins web) ;
- arrêt : SIGTERM puis SIGKILL, uniquement sur une instance possédée (PID file) ;
- détection : une instance déjà en écoute sur le port (même externe) n'est jamais
  doublée ni arrêtée sans consentement explicite ;
- mise à jour : ``git pull --ff-only`` puis ``pnpm install`` dans le dépôt DSH (la
  configuration utilisateur ``~/.dsh`` est hors dépôt et donc préservée).

L'état du harness tient dans ``state/harness.pid`` (PID de l'instance possédée),
``state/harness.url`` (URL+token capturée au démarrage) et ``state/harness.log``
(journal). Ce module ne touche jamais à un processus qu'il n'a pas lancé, hormis sur
demande explicite (mise à jour), et ne tue jamais un PID qui ne ressemble pas à DSH.
"""
from __future__ import annotations

import os
import re
import shutil
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import brlauncher_core as core

#: Port par défaut de l'interface web DSH (packages/experimental/webworker-runtime).
DSH_DEFAULT_PORT = 3080
#: Commande équivalente à `pnpm dsh web` (package.json: script "dsh"), sans pnpm.
DSH_LAUNCH_ARGS = [
    "node",
    "--heapsnapshot-near-heap-limit=1",
    "--report-on-fatalerror",
    "--import",
    "tsx/esm",
    "apps/cli/src/bin.ts",
    "web",
    "--no-open",
]
#: Marqueur de la ligne d'URL que DSH imprime quand le serveur web est prêt.
DSH_URL_MARKER = "dsh web: http"
#: Fragment du point d'entrée DSH, pour reconnaître un PID qui lui appartient vraiment.
DSH_CMDLINE_MARKER = "bin.ts"
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_TAIL_BYTES = 65536


class HarnessError(core.LauncherError):
    """Erreur métier du harness DSH."""


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


class HarnessManager:
    """Cycle de vie du harness DSH : statut, démarrage, arrêt, mise à jour."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        cfg = cfg if cfg is not None else core.load_config()
        harness = cfg.get("harness") or {}
        self.dir = Path(str(harness.get("dir") or (Path.home() / "deepseek-harness")))
        self.port = int(harness.get("port") or DSH_DEFAULT_PORT)
        self.stop_timeout_s = float(harness.get("stop_timeout_s") or 30)
        self.start_timeout_s = float(harness.get("start_timeout_s") or 120)
        self.state_dir = core.launcher_dir() / "state"
        self.pid_file = self.state_dir / "harness.pid"
        self.url_file = self.state_dir / "harness.url"
        self.log_file = self.state_dir / "harness.log"

    # ------------------------------------------------------------------
    # Détection bas niveau
    # ------------------------------------------------------------------
    def _port_listening(self) -> bool:
        """True si un socket écoute sur 127.0.0.1:port (sans savoir qui)."""
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(0.5)
                return sock.connect_ex(("127.0.0.1", self.port)) == 0
        except OSError:
            return False

    def _pid_on_port(self) -> int | None:
        """Meilleur effort : PID du processus en écoute sur le port (via ss)."""
        try:
            out = subprocess.run(
                ["ss", "-ltnp"], capture_output=True, text=True, timeout=5
            ).stdout
        except Exception:
            return None
        for line in out.splitlines():
            parts = line.split()
            if len(parts) < 7:
                continue
            if parts[3].endswith(f":{self.port}"):
                match = re.search(r"pid=(\d+)", line)
                if match:
                    return int(match.group(1))
        return None

    def _read_pid(self) -> int | None:
        try:
            return int(self.pid_file.read_text(encoding="utf-8").strip())
        except Exception:
            return None

    @staticmethod
    def _pid_alive(pid: int | None) -> bool:
        """True si le PID existe et n'est pas un zombie (un zombie est mort)."""
        if not pid:
            return False
        try:
            with open(f"/proc/{pid}/status", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    if line.startswith("State:"):
                        fields = line.split()
                        return len(fields) < 2 or not fields[1].startswith("Z")
        except OSError:
            pass
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    @staticmethod
    def _pid_looks_like_dsh(pid: int | None) -> bool:
        """Vrai si la ligne de commande du PID correspond à l'entrée DSH (bin.ts).

        Indécidable (cmdline illisible) => True, pour ne pas déclarer périmé un PID
        encore valide. Utilisé pour ne jamais arrêter un PID réattribué.
        """
        if not pid:
            return False
        try:
            with open(f"/proc/{pid}/cmdline", encoding="utf-8", errors="replace") as handle:
                cmdline = handle.read()
        except OSError:
            return True
        if not cmdline:
            return True  # processus mort entre-temps ; _pid_alive tranchera
        return DSH_CMDLINE_MARKER in cmdline

    def _file_size(self) -> int:
        try:
            return self.log_file.stat().st_size
        except OSError:
            return 0

    def _tail_log(self, count: int = 120) -> str:
        """Fin du journal, bornée en octets lus (le journal DSH peut être volumineux)."""
        try:
            size = self.log_file.stat().st_size
            with open(self.log_file, "rb") as handle:
                if size > _TAIL_BYTES:
                    handle.seek(size - _TAIL_BYTES)
                data = handle.read()
            text = data.decode("utf-8", errors="replace")
            lines = text.splitlines()
            if size > _TAIL_BYTES and lines:
                lines = lines[1:]  # première ligne potentiellement tronquée
            return _strip_ansi("\n".join(lines[-count:]))
        except OSError:
            return ""

    def _scan_log_for_url(self, offset: int) -> str | None:
        """Cherche la ligne d'URL DSH dans le contenu écrit depuis `offset`."""
        try:
            with open(self.log_file, "r", encoding="utf-8", errors="replace") as handle:
                handle.seek(offset)
                for line in handle:
                    if DSH_URL_MARKER in line:
                        clean = _strip_ansi(line)
                        index = clean.find("http")
                        if index >= 0:
                            return clean[index:].strip()
        except OSError:
            pass
        return None

    def _read_url(self) -> str | None:
        try:
            text = self.url_file.read_text(encoding="utf-8").strip()
            return text or None
        except OSError:
            return None

    def _resolve_executable(self, name: str) -> str:
        """Chemin absolu d'un exécutable : PATH du processus, sinon shells bash.

        Une interface lancée depuis le bureau n'a souvent ni nvm ni node/pnpm dans son
        PATH (nvm est initialisé par ~/.bashrc, pas par le shell de connexion). On retombe
        alors sur un shell interactif qui charge ~/.bashrc, puis sur le shell de connexion.
        Seule une ligne de sortie correspondant à un exécutable existant est retenue.
        """
        found = shutil.which(name)
        if found:
            return found
        for shell in (["bash", "-ic"], ["bash", "-lc"]):
            try:
                proc = subprocess.run(
                    shell + [f"command -v {name}"],
                    capture_output=True, text=True, timeout=20,
                )
            except Exception:
                continue
            for line in proc.stdout.splitlines():
                line = line.strip()
                if line and "\n" not in line and Path(line).exists() and os.access(line, os.X_OK):
                    return line
        raise HarnessError(
            f"Exécutable `{name}` introuvable (PATH du launcher et shells bash). Installez-le "
            f"ou lancez le launcher depuis un environnement où `{name}` est disponible."
        )

    def _child_env(self, resolved: list[str]) -> dict[str, str]:
        """Environnement du process DSH : PATH augmenté des répertoires d'exécutables.

        Une interface lancée depuis le bureau hérite d'un PATH sans nvm ; or DSH lance
        lui-même ``pnpm`` (installateur de plugins web), qui échoue alors en
        « spawn pnpm ENOENT ». Les répertoires des exécutables que le launcher sait
        résoudre sont donc préfixés au PATH de l'enfant (PATH hérité conservé ensuite),
        pour que tout programme lancé par DSH se résolve comme dans un shell
        interactif. ``pnpm`` réellement absent n'est pas bloquant : DSH démarre quand
        même, seul l'installateur de plugins restera inopérant.
        """
        env = os.environ.copy()
        extra: list[str] = []
        for executable in list(resolved):
            try:
                directory = str(Path(executable).resolve().parent)
            except OSError:
                continue
            if directory and directory not in extra:
                extra.append(directory)
        try:
            pnpm = self._resolve_executable("pnpm")
        except HarnessError:
            pnpm = None
        if pnpm:
            directory = str(Path(pnpm).resolve().parent)
            if directory and directory not in extra:
                extra.append(directory)
        inherited = env.get("PATH", "")
        env["PATH"] = os.pathsep.join(part for part in extra + [inherited] if part)
        return env

    # ------------------------------------------------------------------
    # Statut
    # ------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        """État du harness DSH : en cours (possédée/externe), PID, URL, port."""
        result: dict[str, Any] = {
            "ok": True,
            "running": False,
            "owned": False,
            "external": False,
            "pid": None,
            "port": self.port,
            "url": None,
            "dir": str(self.dir),
            "error": None,
        }
        try:
            owned_pid = self._read_pid()
            if owned_pid and self._pid_alive(owned_pid):
                if self._pid_looks_like_dsh(owned_pid):
                    result.update(
                        running=True, owned=True, external=False,
                        pid=owned_pid, url=self._read_url(),
                    )
                    return result
                # PID réattribué à un autre processus : PID file périmé.
                self._quiet_unlink(self.pid_file)
                self._quiet_unlink(self.url_file)
                owned_pid = None
            elif owned_pid:
                self._quiet_unlink(self.pid_file)
                self._quiet_unlink(self.url_file)
            if self._port_listening():
                result.update(running=True, owned=False, external=True, pid=self._pid_on_port())
            return result
        except Exception as exc:  # pragma: no cover - défense UI
            result["ok"] = False
            result["error"] = f"{type(exc).__name__}: {exc}"
            return result

    @staticmethod
    def _quiet_unlink(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    # ------------------------------------------------------------------
    # Démarrage
    # ------------------------------------------------------------------
    def start(self) -> dict[str, Any]:
        """Démarre DSH s'il n'est pas déjà en écoute. Retourne l'URL+token capturée."""
        current = self.status()
        if current["running"]:
            return {
                "ok": True,
                "started": False,
                "already_running": True,
                "owned": bool(current["owned"]),
                "external": bool(current["external"]),
                "url": current["url"],
                "pid": current["pid"],
                "port": self.port,
                "error": None,
            }
        if not self.dir.is_dir():
            raise HarnessError(f"Répertoire DSH introuvable : {self.dir}")

        node = self._resolve_executable("node")
        child_env = self._child_env([node])
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._quiet_unlink(self.url_file)  # session précédente éventuelle
        offset = self._file_size()
        command = [node] + DSH_LAUNCH_ARGS[1:]
        with open(self.log_file, "a", encoding="utf-8", errors="replace") as log:
            log.write(f"\n# démarrage DSH ({time.strftime('%Y-%m-%d %H:%M:%S')})\n")
            log.flush()
            proc = subprocess.Popen(
                command,
                cwd=str(self.dir),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=child_env,
            )
        self.pid_file.write_text(str(proc.pid), encoding="utf-8")

        deadline = time.time() + self.start_timeout_s
        url: str | None = None
        while time.time() < deadline:
            if not self._pid_alive(proc.pid):
                break  # terminé avant l'URL : erreur au démarrage
            url = self._scan_log_for_url(offset)
            if url:
                break
            time.sleep(0.5)

        if url:
            try:
                self.url_file.write_text(url, encoding="utf-8")
            except OSError:
                pass
            return {
                "ok": True,
                "started": True,
                "already_running": False,
                "owned": True,
                "external": False,
                "url": url,
                "pid": proc.pid,
                "port": self.port,
                "error": None,
            }
        error_detail = self._tail_log(40)
        if self._pid_alive(proc.pid):
            return {
                "ok": False,
                "started": False,
                "already_running": False,
                "owned": True,
                "external": False,
                "url": None,
                "pid": proc.pid,
                "port": self.port,
                "error": f"DSH démarré (PID {proc.pid}) mais URL non détectée dans le temps imparti.",
                "log_tail": error_detail,
            }
        self._quiet_unlink(self.pid_file)
        return {
            "ok": False,
            "started": False,
            "already_running": False,
            "owned": False,
            "external": False,
            "url": None,
            "pid": None,
            "port": self.port,
            "error": "Le processus DSH s'est arrêté avant que l'interface web soit prête.",
            "log_tail": error_detail,
        }

    # ------------------------------------------------------------------
    # Arrêt
    # ------------------------------------------------------------------
    def _reap(self, pid: int | None) -> None:
        """Récupère un processus enfant zombie (best effort ; ignoré si non enfant)."""
        if not pid:
            return
        try:
            os.waitpid(pid, os.WNOHANG)
        except (ChildProcessError, OSError):
            pass

    def _stop_pid(self, pid: int) -> dict[str, Any]:
        """SIGTERM puis SIGKILL sur un PID (groupe si possible). Retourne l'état."""
        outcome: dict[str, Any] = {"stopped": False, "pid": pid, "forced": False}
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                outcome["stopped"] = True
                self._reap(pid)
                return outcome
        deadline = time.time() + self.stop_timeout_s
        while time.time() < deadline and self._pid_alive(pid):
            time.sleep(0.3)
        if self._pid_alive(pid):
            outcome["forced"] = True
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            time.sleep(0.5)
        outcome["stopped"] = not self._pid_alive(pid)
        if outcome["stopped"]:
            self._reap(pid)
        return outcome

    def stop(self, *, force: bool = False) -> dict[str, Any]:
        """Arrête l'instance DSH possédée. Une instance externe n'est arrêtée que si force."""
        current = self.status()
        if not current["running"]:
            return {
                "ok": True, "stopped": False, "owned": False, "external": False,
                "reason": "aucune instance DSH en cours", "pid": None, "port": self.port,
            }
        if current["owned"]:
            pid = int(current["pid"])
            outcome = self._stop_pid(pid)
            self._quiet_unlink(self.pid_file)
            self._quiet_unlink(self.url_file)
            return {
                "ok": True, "stopped": bool(outcome["stopped"]), "owned": True, "external": False,
                "reason": "arrêté" if outcome["stopped"] else "échec d'arrêt",
                "pid": pid, "port": self.port, "forced": outcome.get("forced", False),
            }
        if force:
            pid = int(current["pid"] or 0)
            outcome = self._stop_pid(pid) if pid else {"stopped": False, "forced": False}
            return {
                "ok": True, "stopped": bool(outcome.get("stopped")), "owned": False, "external": True,
                "reason": "instance externe arrêtée" if outcome.get("stopped") else "échec d'arrêt",
                "pid": pid or None, "port": self.port, "forced": outcome.get("forced", False),
            }
        return {
            "ok": True, "stopped": False, "owned": False, "external": True,
            "reason": "instance externe non possédée (elle n'est pas arrêtée par le launcher)",
            "pid": current["pid"], "port": self.port,
        }

    # ------------------------------------------------------------------
    # Mise à jour
    # ------------------------------------------------------------------
    def _run_logged(self, command: list[str]) -> dict[str, Any]:
        """Exécute une commande dans le dépôt DSH, journalise et renvoie un résumé."""
        with open(self.log_file, "a", encoding="utf-8", errors="replace") as log:
            log.write(f"\n# $ {' '.join(command)} ({time.strftime('%Y-%m-%d %H:%M:%S')})\n")
            log.flush()
            proc = subprocess.run(
                command, cwd=str(self.dir), stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, errors="replace",
            )
            output = proc.stdout or ""
            log.write(output)
            log.flush()
        clean = _strip_ansi(output)
        tail = "\n".join(clean.splitlines()[-40:])
        return {"command": " ".join(command), "returncode": proc.returncode, "output_tail": tail}

    def update(self, *, stop_running: bool = True) -> dict[str, Any]:
        """Met à jour DSH : arrêt (consenti), `git pull --ff-only`, puis `pnpm install`."""
        if not self.dir.is_dir():
            raise HarnessError(f"Répertoire DSH introuvable : {self.dir}")
        # Exécutables résolus d'abord : échec rapide (et message clair) si pnpm est absent,
        # avant d'arrêter DSH pour rien.
        git = self._resolve_executable("git")
        pnpm = self._resolve_executable("pnpm")
        result: dict[str, Any] = {
            "ok": True, "stopped": False, "stop_reason": None,
            "git": None, "pnpm": None, "port": self.port, "error": None,
        }
        current = self.status()
        if stop_running and current["running"]:
            # La mise à jour emporte l'arrêt, même d'une instance externe (consenti par le clic).
            stopped = self.stop(force=True)
            result["stopped"] = bool(stopped.get("stopped"))
            result["stop_reason"] = stopped.get("reason")
            deadline = time.time() + self.stop_timeout_s
            while time.time() < deadline and self._port_listening():
                time.sleep(0.3)

        result["git"] = self._run_logged([git, "pull", "--ff-only"])
        if result["git"]["returncode"] != 0:
            result["ok"] = False
            result["error"] = (
                "git pull --ff-only a échoué (conflit ou divergence). Déposez ou réconciliez "
                "les modifications locales du dépôt DSH, puis relancez la mise à jour."
            )
            return result

        result["pnpm"] = self._run_logged([pnpm, "install"])
        if result["pnpm"]["returncode"] != 0:
            result["ok"] = False
            result["error"] = "`pnpm install` a échoué ; consultez le journal du harness."
        return result


def harness_status(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Raccourci lisible pour la CLI / le rafraîchissement de l'interface."""
    return HarnessManager(cfg).status()
