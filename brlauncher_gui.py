#!/usr/bin/python3
"""BlackRiver Launcher — interface GTK4/libadwaita (Halogen Flash + DeepRiver Flash).

L'interface est strictement un client du cœur `brlauncher_core` :
- elle n'arrête, ne redémarre et ne modifie jamais un moteur non possédé ;
- les démarrages/arrêts s'exécutent dans des threads et passent par les mêmes
  garde-fous que la CLI (RAM/GTT, KFD, ports réservés, un seul gros moteur) ;
- les options Halogen sont persistées dans config/launcher.json.
"""
from __future__ import annotations

import copy
import json
import os
import shlex
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
gi.require_version("Pango", "1.0")
from gi.repository import Adw, Gio, GLib, Gtk, Pango  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import brlauncher_core as core  # noqa: E402
import brlauncher_gufo as gufo_mod  # noqa: E402
import brlauncher_npu as npu_mod  # noqa: E402


class LauncherApp(Adw.Application):
    def __init__(self) -> None:
        super().__init__(application_id="ai.blackriver.Launcher")
        smoke_raw = os.environ.get("BRLAUNCHER_GUI_SMOKE_MS", "").strip()
        if smoke_raw.isdigit() or os.environ.get("BRLAUNCHER_GUI_NON_UNIQUE", "").strip():
            # Un smoke test (ou une instance de test) ne doit pas être absorbé par
            # l'instance GUI déjà ouverte sur le même bus de session.
            self.set_flags(self.get_flags() | Gio.ApplicationFlags.NON_UNIQUE)
        self.cfg = core.load_config()
        self.catalog = core.load_catalog()
        self.local_images: list[str] = []
        self.hal_rows: list[dict[str, Any]] = []
        self.dr_rows: list[dict[str, Any]] = []
        self.gufo_rows: list[dict[str, Any]] = []
        self.omni_rows: list[dict[str, Any]] = []
        self._hal_rows_by_key: dict[str, dict[str, Any]] = {}
        self._hal_row_keys: dict[Gtk.ListBoxRow, str] = {}
        self._dr_rows_by_id: dict[str, dict[str, Any]] = {}
        self._dr_row_ids: dict[Gtk.ListBoxRow, str] = {}
        self._gufo_rows_by_key: dict[str, dict[str, Any]] = {}
        self._gufo_row_keys: dict[Gtk.ListBoxRow, str] = {}
        self.hal_status: dict[str, Any] = {}
        self.dr_status: dict[str, Any] = {}
        self.gufo_status: dict[str, Any] = {}
        self.omni_status: dict[str, Any] = {}
        self.selected_gufo_key: str | None = None
        self.gufo_spec: dict[str, Any] | None = None
        self.gufo_update_info: dict[str, Any] | None = None
        self.gufo_overrides: dict[str, Any] = {}
        self._gufo_downloading: bool = False
        self._gufo_download_task: Any = None
        self._gufo_download_progress: dict[str, Any] = {}
        self.gateway_status: dict[str, Any] = {}
        self.riverflash_status: dict[str, Any] = {}
        self.harness_status: dict[str, Any] = {}
        self.report: dict[str, Any] | None = None
        self.npu_catalog: dict[str, Any] = {}
        try:
            self.npu_catalog = npu_mod.npu_catalog()
        except Exception:
            self.npu_catalog = {}
        self.npu_rows: list[dict[str, Any]] = []
        self.npu_selection: dict[str, Any] = {}
        self.npu_model_checks: dict[str, Gtk.CheckButton] = {}
        self.npu_model_badges: dict[str, Gtk.Label] = {}
        self.npu_model_rows: dict[str, Adw.ActionRow] = {}
        self.npu_choice_combos: dict[str, Adw.ComboRow] = {}
        self.npu_choice_options: dict[str, list[str | None]] = {}
        self.npu_choice_handlers: dict[str, int] = {}
        self.npu_choice_labels: dict[str, list[str]] = {}
        self._npu_ui_syncing = False
        self._npu_config_seq = 0
        self._npu_downloading = False
        self._npu_download_task: Any = None
        self._npu_download_progress: dict[str, Any] = {}
        self._npu_progress_visible = False
        self._npu_last_download_message = ""
        self._rf_ui_syncing = False
        self._rf_inventory_text = ""
        self._rf_jobs_text = ""
        self._rf_ttl_timeout_id = 0
        self._initial_refresh_done = False
        self._busy = False
        self._refreshing = False
        self._loading = True
        self._hal_query = ""
        self._hal_input_error: str | None = None
        self._hal_spec: dict[str, Any] | None = None
        self.hal_update_info: dict[str, Any] | None = None
        self._hal_downloading = False
        self._hal_download_task: Any = None
        self._hal_download_progress: dict[str, Any] = {}
        self._plan_timeout_id = 0
        self._option_timeout_id = 0
        self._timer_id = 0
        self._smoke_ms = 0
        smoke_raw = os.environ.get("BRLAUNCHER_GUI_SMOKE_MS", "").strip()
        if smoke_raw.isdigit():
            self._smoke_ms = int(smoke_raw)
        self._smoke_reported = False
        self._context_keys = ["1m", "native"]
        self.selected_hal_key: str | None = None
        self.selected_dr_id: str | None = None
        self.connect("activate", self._on_activate)

    # ------------------------------------------------------------------
    # Cycle de vie de l'application
    # ------------------------------------------------------------------

    def _on_activate(self, _app: Adw.Application) -> None:
        window = getattr(self, "window", None)
        live_windows = list(self.get_windows() or [])
        if window is not None and any(w is window for w in live_windows):
            # Fenêtre encore vivante : la restaurer et la remettre au premier plan.
            try:
                window.unminimize()
            except Exception:
                pass
            window.present()
            return
        if window is not None:
            # Ancienne fenêtre détruite : ne pas réutiliser un widget mort.
            self.window = None
        self._build_ui()
        self._load_initial_data()
        self.window.present()
        self._start_refresh_thread()
        self._timer_id = GLib.timeout_add_seconds(8, self._on_timer_tick)
        if self._smoke_ms > 0:
            GLib.timeout_add(self._smoke_ms, self._on_smoke_quit)

    def _on_smoke_quit(self) -> bool:
        if not self._smoke_reported:
            rf_summary = (self.riverflash_status or {}).get("apps_summary") or {}
            print(
                "GUI_SMOKE_NO_REFRESH hal_rows=%d dr_rows=%d gufo_rows=%d npu_rows=%d npu_ready=%d npu_selected=%d"
                " rf_apps=%d rf_ready=%d"
                % (
                    len(self.hal_rows),
                    len(self.dr_rows),
                    len(self.gufo_rows),
                    len(self.npu_rows),
                    sum(1 for row in self.npu_rows if row.get("ready")),
                    sum(1 for row in self.npu_rows if row.get("selected")),
                    int(rf_summary.get("total") or 0),
                    int(rf_summary.get("ready") or 0),
                ),
                flush=True,
            )
        self.quit()
        return False

    def _on_timer_tick(self) -> bool:
        if not self._busy and not self._refreshing:
            self._start_refresh_thread()
        return True

    def _on_close_request(self, *_args: Any) -> bool:
        if self._timer_id:
            GLib.source_remove(self._timer_id)
            self._timer_id = 0
        if self._plan_timeout_id:
            GLib.source_remove(self._plan_timeout_id)
            self._plan_timeout_id = 0
        if self._option_timeout_id:
            GLib.source_remove(self._option_timeout_id)
            self._option_timeout_id = 0
        if self._rf_ttl_timeout_id:
            GLib.source_remove(self._rf_ttl_timeout_id)
            self._rf_ttl_timeout_id = 0
        self.window = None
        # Quitte toujours réellement l'application après fermeture de la fenêtre,
        # pour qu'une relance depuis le bureau ne reste pas bloquée sur un processus
        # sans fenêtre.
        self.quit()
        return False

    def _on_window_destroy(self, window: Any, *_args: Any) -> None:
        if getattr(self, "window", None) is window:
            self.window = None

    def _toast(self, message: str) -> None:
        try:
            self.toast_overlay.add_toast(Adw.Toast.new(message))
        except Exception:
            pass

    @staticmethod
    def _set_status(label: Gtk.Label, text: str, kind: str | None = None) -> None:
        for css in ("success", "warning", "error"):
            label.remove_css_class(css)
        if kind:
            label.add_css_class(kind)
        label.set_text(text)

    # ------------------------------------------------------------------
    # Construction de l'interface
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        self.window = Adw.ApplicationWindow(application=self)
        self.window.set_title("BlackRiver Launcher")
        self.window.set_default_size(1280, 860)
        self.window.set_size_request(980, 640)
        self.window.connect("close-request", self._on_close_request)
        self.window.connect("destroy", self._on_window_destroy)

        self.toast_overlay = Adw.ToastOverlay()
        self.window.set_content(self.toast_overlay)
        toolbar = Adw.ToolbarView()
        self.toast_overlay.set_child(toolbar)

        header = Adw.HeaderBar()
        self.stack = Adw.ViewStack()
        self.stack.add_titled(self._build_halogen_page(), "halogen", "Halogen Flash")
        self.stack.add_titled(self._build_deepriver_page(), "deepriver", "DeepRiver Flash")
        self.stack.add_titled(self._build_gufo_page(), "gufo", "Gufo")
        self.stack.add_titled(self._build_npu_page(), "npu", "Modèles NPU")
        self.stack.add_titled(self._build_riverfield_page(), "riverfield", "Riverfield")
        self.stack.add_titled(self._build_harness_page(), "harness", "Harness DSH")
        self.stack.add_titled(self._build_services_page(), "services", "Gateway / NPU")
        switcher = Adw.ViewSwitcher(stack=self.stack)
        switcher.set_policy(Adw.ViewSwitcherPolicy.WIDE)
        header.set_title_widget(switcher)

        refresh_btn = Gtk.Button.new_from_icon_name("view-refresh-symbolic")
        refresh_btn.set_tooltip_text("Rafraîchir l'état, les ressources et les garde-fous")
        refresh_btn.connect("clicked", self._on_refresh_clicked)
        header.pack_start(refresh_btn)
        toolbar.add_top_bar(header)

        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        resource_bar = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        resource_bar.set_margin_top(10)
        resource_bar.set_margin_bottom(6)
        resource_bar.set_margin_start(16)
        resource_bar.set_margin_end(16)
        self.res_label = Gtk.Label(label="Ressources : chargement…", xalign=0)
        self.res_label.set_wrap(True)
        self.res_label.add_css_class("caption")
        self.guard_label = Gtk.Label(label="", xalign=0)
        self.guard_label.set_wrap(True)
        self.guard_label.add_css_class("caption")
        self.res_refresh_spinner = Gtk.Spinner()
        self.res_refresh_spinner.set_visible(False)
        res_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        res_row.append(self.res_label)
        self.res_label.set_hexpand(True)
        res_row.append(self.res_refresh_spinner)
        resource_bar.append(res_row)
        resource_bar.append(self.guard_label)
        self.res_refresh_spinner.set_valign(Gtk.Align.CENTER)
        root.append(resource_bar)
        root.append(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL))
        root.append(self.stack)
        toolbar.set_content(root)

    def _make_text_view(self, min_height: int) -> tuple[Gtk.ScrolledWindow, Gtk.TextView, Gtk.TextBuffer]:
        view = Gtk.TextView()
        view.set_editable(False)
        view.set_cursor_visible(False)
        view.set_monospace(True)
        view.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        view.set_left_margin(8)
        view.set_right_margin(8)
        view.set_top_margin(6)
        view.set_bottom_margin(6)
        scrolled = Gtk.ScrolledWindow()
        scrolled.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.AUTOMATIC)
        scrolled.set_min_content_height(min_height)
        scrolled.set_child(view)
        return scrolled, view, view.get_buffer()

    def _make_entry_row(self, title: str) -> Adw.EntryRow:
        row = Adw.EntryRow()
        row.set_title(title)
        return row

    def _make_actions(self) -> tuple[Gtk.Box, Gtk.Button, Gtk.Button, Gtk.Spinner, Gtk.Label]:
        box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        start_btn = Gtk.Button(label="Démarrer")
        start_btn.add_css_class("suggested-action")
        stop_btn = Gtk.Button(label="Arrêter")
        stop_btn.add_css_class("destructive-action")
        spinner = Gtk.Spinner()
        spinner.set_visible(False)
        spinner.set_valign(Gtk.Align.CENTER)
        box.append(start_btn)
        box.append(stop_btn)
        box.append(spinner)
        status = Gtk.Label(label="Aucune opération en cours.", xalign=0)
        status.set_wrap(True)
        status.set_selectable(True)
        status.add_css_class("caption")
        status.add_css_class("dim-label")
        return box, start_btn, stop_btn, spinner, status

    # ---------------------------- Halogen -----------------------------

    def _build_halogen_page(self) -> Gtk.Widget:
        paned = Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL)
        paned.set_wide_handle(True)
        paned.set_position(400)

        left = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        left.set_margin_top(10)
        left.set_margin_bottom(10)
        left.set_margin_start(10)
        left.set_margin_end(6)
        self.hal_search = Gtk.SearchEntry()
        self.hal_search.set_placeholder_text("Filtrer les variantes (nom, clé, géométrie)…")
        self.hal_search.connect("search-changed", self._on_hal_search_changed)
        left.append(self.hal_search)
        self.hal_listbox = Gtk.ListBox()
        self.hal_listbox.set_selection_mode(Gtk.SelectionMode.SINGLE)
        self.hal_listbox.set_filter_func(self._hal_filter)
        self.hal_listbox.connect("row-selected", self._on_hal_row_selected)
        hal_scroll = Gtk.ScrolledWindow()
        hal_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        hal_scroll.set_vexpand(True)
        hal_scroll.set_child(self.hal_listbox)
        hal_frame = Gtk.Frame()
        hal_frame.set_child(hal_scroll)
        left.append(hal_frame)
        paned.set_start_child(left)
        paned.set_resize_start_child(False)
        paned.set_shrink_start_child(False)

        right_scroll = Gtk.ScrolledWindow()
        right_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        right_scroll.set_hexpand(True)
        right_scroll.set_vexpand(True)
        right = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        right.set_margin_top(12)
        right.set_margin_bottom(16)
        right.set_margin_start(14)
        right.set_margin_end(14)
        right_scroll.set_child(right)
        paned.set_end_child(right_scroll)

        self.hal_title = Gtk.Label(label="Sélectionnez une variante Halogen", xalign=0)
        self.hal_title.set_wrap(True)
        self.hal_title.add_css_class("title-3")
        right.append(self.hal_title)

        self.hal_badges = Gtk.Label(label="", xalign=0)
        self.hal_badges.set_wrap(True)
        self.hal_badges.add_css_class("caption")
        self.hal_badges.add_css_class("dim-label")
        right.append(self.hal_badges)

        self.hal_state_label = Gtk.Label(label="", xalign=0)
        self.hal_state_label.set_wrap(True)
        self.hal_state_label.set_selectable(True)
        right.append(self.hal_state_label)

        self.hal_summary = Gtk.Label(label="", xalign=0)
        self.hal_summary.set_wrap(True)
        self.hal_summary.set_selectable(True)
        right.append(self.hal_summary)

        self.hal_blockers = Gtk.Label(label="", xalign=0)
        self.hal_blockers.set_wrap(True)
        self.hal_blockers.set_selectable(True)
        right.append(self.hal_blockers)

        self.hal_options_group = Adw.PreferencesGroup(
            title="Options Halogen",
            description=(
                "Contexte, slots KV et pool KV sont configurables séparément. "
                "Les options sont enregistrées et réutilisées par la CLI et l'interface."
            ),
        )
        self.hal_context_combo = Adw.ComboRow()
        self.hal_context_combo.set_title("Profil de contexte")
        self.hal_context_combo.set_subtitle("1m = 1 048 576 tokens · native = 262 144 tokens")
        self.hal_context_combo.set_property("use-subtitle", True)
        context_labels = [
            f"{key} — {core.HALOGEN_CONTEXT_PROFILES[key]['context']:,} tokens"
            for key in self._context_keys
        ]
        self.hal_context_combo.set_model(Gtk.StringList.new(context_labels))
        self.hal_context_combo.connect("notify::selected", self._on_hal_option_changed)
        self.hal_options_group.add(self.hal_context_combo)

        self.hal_slots_row = Adw.SpinRow.new_with_range(1, 16, 1)
        self.hal_slots_row.set_title("Slots KV (HALOGEN_KV_SLOTS)")
        self.hal_slots_row.set_subtitle("1 à 16 ; ignoré pour Loom/Inkling")
        try:
            self.hal_slots_row.set_digits(0)
        except Exception:
            pass
        self.hal_slots_row.connect("notify::value", self._on_hal_option_changed)
        self.hal_options_group.add(self.hal_slots_row)

        self.hal_pool_row = self._make_entry_row("Pool KV (positions ; vide ou auto = contexte)")
        self.hal_pool_row.connect("notify::text", self._on_hal_option_changed)
        self.hal_options_group.add(self.hal_pool_row)

        self.hal_kv8_row = Adw.SwitchRow()
        self.hal_kv8_row.set_title("Cache KV 8-bit (HALOGEN_KV8)")
        self.hal_kv8_row.set_subtitle("Désactivé par défaut ; bloqué pour certains presets")
        self.hal_kv8_row.connect("notify::active", self._on_hal_option_changed)
        self.hal_options_group.add(self.hal_kv8_row)

        self.hal_vision_combo = Adw.ComboRow()
        self.hal_vision_combo.set_title("Tour vision")
        self.hal_vision_combo.set_subtitle("Auto suit la variante et l'image locale")
        self.hal_vision_combo.set_property("use-subtitle", True)
        self.hal_vision_combo.set_model(
            Gtk.StringList.new(["Auto (selon la variante)", "Oui", "Non"])
        )
        self.hal_vision_combo.connect("notify::selected", self._on_hal_option_changed)
        self.hal_options_group.add(self.hal_vision_combo)

        self.hal_prefill_row = self._make_entry_row("Prefill max (vide ou auto = max_tok du profil)")
        self.hal_prefill_row.connect("notify::text", self._on_hal_option_changed)
        self.hal_options_group.add(self.hal_prefill_row)

        self.hal_cache_row = self._make_entry_row("Dossier cache prompt (vide = désactivé ; monté sur /cache)")
        self.hal_cache_row.connect("notify::text", self._on_hal_option_changed)
        self.hal_options_group.add(self.hal_cache_row)
        right.append(self.hal_options_group)

        self.hal_estimate = Gtk.Label(label="", xalign=0)
        self.hal_estimate.set_wrap(True)
        self.hal_estimate.set_selectable(True)
        right.append(self.hal_estimate)

        self.hal_cmd_expander = Gtk.Expander(label="Commande podman prévue")
        cmd_scroll, self.hal_cmd_view, self.hal_cmd_buffer = self._make_text_view(110)
        self.hal_cmd_expander.set_child(cmd_scroll)
        right.append(self.hal_cmd_expander)

        action_box, self.hal_start_btn, self.hal_stop_btn, self.hal_spinner, self.hal_op_label = (
            self._make_actions()
        )
        self.hal_start_btn.connect("clicked", self._on_hal_start_clicked)
        self.hal_stop_btn.connect("clicked", self._on_hal_stop_clicked)
        right.append(action_box)
        right.append(self.hal_op_label)

        hal_dl_title = Gtk.Label(label="Téléchargement explicite des poids", xalign=0)
        hal_dl_title.add_css_class("heading")
        right.append(hal_dl_title)
        hal_dl_note = Gtk.Label(
            label=(
                "Seuls les fichiers manquants de la variante sélectionnée sont téléchargés, "
                "après confirmation. Les transferts sont reprenables (.partial + Range HTTP) "
                "et vérifiés par taille et SHA-256 avant publication atomique et reçu "
                ".verified.json ; les fichiers existants en conflit ne sont jamais écrasés. "
                "Aucun téléchargement n'est déclenché automatiquement."
            ),
            xalign=0,
        )
        hal_dl_note.set_wrap(True)
        hal_dl_note.add_css_class("caption")
        hal_dl_note.add_css_class("dim-label")
        right.append(hal_dl_note)
        hal_dl_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.hal_download_btn = Gtk.Button(label="Télécharger les fichiers manquants")
        self.hal_download_btn.add_css_class("suggested-action")
        self.hal_download_btn.set_sensitive(False)
        self.hal_download_btn.connect("clicked", self._on_hal_download_clicked)
        self.hal_cancel_download_btn = Gtk.Button(label="Annuler le téléchargement")
        self.hal_cancel_download_btn.add_css_class("destructive-action")
        self.hal_cancel_download_btn.set_sensitive(False)
        self.hal_cancel_download_btn.connect(
            "clicked", self._on_hal_cancel_download_clicked
        )
        hal_dl_row.append(self.hal_download_btn)
        hal_dl_row.append(self.hal_cancel_download_btn)
        right.append(hal_dl_row)
        self.hal_download_progress = Gtk.ProgressBar()
        self.hal_download_progress.set_hexpand(True)
        self.hal_download_progress.set_visible(False)
        right.append(self.hal_download_progress)
        self.hal_download_label = Gtk.Label(
            label="Aucun téléchargement en cours ; sélectionnez une variante pour voir les fichiers manquants.",
            xalign=0,
        )
        self.hal_download_label.set_wrap(True)
        self.hal_download_label.set_selectable(True)
        self.hal_download_label.add_css_class("caption")
        self.hal_download_label.add_css_class("dim-label")
        right.append(self.hal_download_label)

        update_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.hal_update_check_btn = Gtk.Button(label="Vérifier la mise à jour")
        self.hal_update_check_btn.set_tooltip_text(
            "Comparer l'image Halogen locale aux tags publiés (lecture seule, aucun téléchargement)"
        )
        self.hal_update_check_btn.connect("clicked", self._on_hal_check_update_clicked)
        self.hal_update_apply_btn = Gtk.Button(label="Mettre à jour l'image")
        self.hal_update_apply_btn.add_css_class("suggested-action")
        self.hal_update_apply_btn.set_tooltip_text(
            "Télécharger l'image runtime Halogen après confirmation ; le conteneur actif et les poids ne sont jamais modifiés"
        )
        self.hal_update_apply_btn.connect("clicked", self._on_hal_update_clicked)
        update_row.append(self.hal_update_check_btn)
        update_row.append(self.hal_update_apply_btn)
        right.append(update_row)
        self.hal_update_label = Gtk.Label(
            label="Image Halogen : vérifiez les mises à jour ; les poids ne sont jamais modifiés.",
            xalign=0,
        )
        self.hal_update_label.set_wrap(True)
        self.hal_update_label.set_selectable(True)
        self.hal_update_label.add_css_class("caption")
        self.hal_update_label.add_css_class("dim-label")
        right.append(self.hal_update_label)

        self.hal_logs_expander = Gtk.Expander(label="Journaux du conteneur Halogen possédé")
        logs_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        logs_scroll, self.hal_logs_view, self.hal_logs_buffer = self._make_text_view(180)
        logs_box.append(logs_scroll)
        logs_btn_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        logs_refresh_btn = Gtk.Button(label="Rafraîchir les journaux")
        logs_refresh_btn.set_halign(Gtk.Align.START)
        logs_refresh_btn.connect("clicked", lambda *_a: self._refresh_halogen_logs())
        logs_btn_row.append(logs_refresh_btn)
        logs_box.append(logs_btn_row)
        self.hal_logs_expander.set_child(logs_box)
        self.hal_logs_expander.connect("notify::expanded", self._on_hal_logs_expanded)
        right.append(self.hal_logs_expander)
        return paned

    # ---------------------------- DeepRiver ---------------------------

    def _build_deepriver_page(self) -> Gtk.Widget:
        paned = Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL)
        paned.set_wide_handle(True)
        paned.set_position(400)

        left = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        left.set_margin_top(10)
        left.set_margin_bottom(10)
        left.set_margin_start(10)
        left.set_margin_end(6)
        self.dr_listbox = Gtk.ListBox()
        self.dr_listbox.set_selection_mode(Gtk.SelectionMode.SINGLE)
        self.dr_listbox.connect("row-selected", self._on_dr_row_selected)
        dr_scroll = Gtk.ScrolledWindow()
        dr_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        dr_scroll.set_vexpand(True)
        dr_scroll.set_child(self.dr_listbox)
        dr_frame = Gtk.Frame()
        dr_frame.set_child(dr_scroll)
        left.append(dr_frame)
        paned.set_start_child(left)
        paned.set_resize_start_child(False)
        paned.set_shrink_start_child(False)

        right_scroll = Gtk.ScrolledWindow()
        right_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        right_scroll.set_hexpand(True)
        right_scroll.set_vexpand(True)
        right = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        right.set_margin_top(12)
        right.set_margin_bottom(16)
        right.set_margin_start(14)
        right.set_margin_end(14)
        right_scroll.set_child(right)
        paned.set_end_child(right_scroll)

        self.dr_title = Gtk.Label(label="Sélectionnez un profil DeepRiver", xalign=0)
        self.dr_title.set_wrap(True)
        self.dr_title.add_css_class("title-3")
        right.append(self.dr_title)

        self.dr_badges = Gtk.Label(label="", xalign=0)
        self.dr_badges.set_wrap(True)
        self.dr_badges.add_css_class("caption")
        self.dr_badges.add_css_class("dim-label")
        right.append(self.dr_badges)

        self.dr_state_label = Gtk.Label(label="", xalign=0)
        self.dr_state_label.set_wrap(True)
        self.dr_state_label.set_selectable(True)
        right.append(self.dr_state_label)

        self.dr_summary = Gtk.Label(label="", xalign=0)
        self.dr_summary.set_wrap(True)
        self.dr_summary.set_selectable(True)
        right.append(self.dr_summary)

        self.dr_blockers = Gtk.Label(label="", xalign=0)
        self.dr_blockers.set_wrap(True)
        self.dr_blockers.set_selectable(True)
        right.append(self.dr_blockers)

        self.dr_cmd_expander = Gtk.Expander(label="Commande start.sh prévue")
        cmd_scroll, self.dr_cmd_view, self.dr_cmd_buffer = self._make_text_view(90)
        self.dr_cmd_expander.set_child(cmd_scroll)
        right.append(self.dr_cmd_expander)

        action_box, self.dr_start_btn, self.dr_stop_btn, self.dr_spinner, self.dr_op_label = (
            self._make_actions()
        )
        self.dr_start_btn.connect("clicked", self._on_dr_start_clicked)
        self.dr_stop_btn.connect("clicked", self._on_dr_stop_clicked)
        right.append(action_box)
        right.append(self.dr_op_label)

        self.dr_logs_expander = Gtk.Expander(label="Journaux DeepRiver (LOG_DIR isolé du launcher)")
        logs_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        logs_scroll, self.dr_logs_view, self.dr_logs_buffer = self._make_text_view(180)
        logs_box.append(logs_scroll)
        logs_btn_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        logs_refresh_btn = Gtk.Button(label="Rafraîchir les journaux")
        logs_refresh_btn.set_halign(Gtk.Align.START)
        logs_refresh_btn.connect("clicked", lambda *_a: self._refresh_deepriver_logs())
        logs_btn_row.append(logs_refresh_btn)
        logs_box.append(logs_btn_row)
        self.dr_logs_expander.set_child(logs_box)
        self.dr_logs_expander.connect("notify::expanded", self._on_dr_logs_expanded)
        right.append(self.dr_logs_expander)
        return paned

    # ---------------------------- Gufo --------------------------------

    def _build_gufo_page(self) -> Gtk.Widget:
        paned = Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL)
        paned.set_wide_handle(True)
        paned.set_position(400)

        left = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        left.set_margin_top(10)
        left.set_margin_bottom(10)
        left.set_margin_start(10)
        left.set_margin_end(6)
        self.gufo_search = Gtk.SearchEntry()
        self.gufo_search.set_placeholder_text("Filtrer les presets Gufo…")
        self.gufo_search.connect("search-changed", self._on_gufo_search_changed)
        left.append(self.gufo_search)
        self.gufo_listbox = Gtk.ListBox()
        self.gufo_listbox.set_selection_mode(Gtk.SelectionMode.SINGLE)
        self.gufo_listbox.set_filter_func(self._gufo_filter)
        self.gufo_listbox.connect("row-selected", self._on_gufo_row_selected)
        gufo_scroll = Gtk.ScrolledWindow()
        gufo_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        gufo_scroll.set_vexpand(True)
        gufo_scroll.set_child(self.gufo_listbox)
        gufo_frame = Gtk.Frame()
        gufo_frame.set_child(gufo_scroll)
        left.append(gufo_frame)
        paned.set_start_child(left)
        paned.set_resize_start_child(False)
        paned.set_shrink_start_child(False)

        right_scroll = Gtk.ScrolledWindow()
        right_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        right_scroll.set_hexpand(True)
        right_scroll.set_vexpand(True)
        right = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        right.set_margin_top(12)
        right.set_margin_bottom(16)
        right.set_margin_start(14)
        right.set_margin_end(14)
        right_scroll.set_child(right)
        paned.set_end_child(right_scroll)

        self.gufo_title = Gtk.Label(label="Sélectionnez un preset Gufo", xalign=0)
        self.gufo_title.set_wrap(True)
        self.gufo_title.add_css_class("title-3")
        right.append(self.gufo_title)

        self.gufo_badges = Gtk.Label(label="", xalign=0)
        self.gufo_badges.set_wrap(True)
        self.gufo_badges.add_css_class("caption")
        self.gufo_badges.add_css_class("dim-label")
        right.append(self.gufo_badges)

        self.gufo_state_label = Gtk.Label(label="", xalign=0)
        self.gufo_state_label.set_wrap(True)
        self.gufo_state_label.set_selectable(True)
        right.append(self.gufo_state_label)

        self.gufo_summary = Gtk.Label(label="", xalign=0)
        self.gufo_summary.set_wrap(True)
        self.gufo_summary.set_selectable(True)
        right.append(self.gufo_summary)

        self.gufo_context_row = self._make_entry_row("Contexte (vide = preset)")
        self.gufo_context_row.connect("notify::text", self._on_gufo_context_changed)
        right.append(self.gufo_context_row)

        self.gufo_cmd_expander = Gtk.Expander(label="Commande podman prévue")
        cmd_scroll, self.gufo_cmd_view, self.gufo_cmd_buffer = self._make_text_view(110)
        self.gufo_cmd_expander.set_child(cmd_scroll)
        right.append(self.gufo_cmd_expander)

        action_box, self.gufo_start_btn, self.gufo_stop_btn, self.gufo_spinner, self.gufo_op_label = (
            self._make_actions()
        )
        self.gufo_start_btn.connect("clicked", self._on_gufo_start_clicked)
        self.gufo_stop_btn.connect("clicked", self._on_gufo_stop_clicked)
        right.append(action_box)
        right.append(self.gufo_op_label)

        self.gufo_download_btn = Gtk.Button(label="Télécharger les fichiers manquants")
        self.gufo_download_btn.add_css_class("suggested-action")
        self.gufo_download_btn.connect("clicked", self._on_gufo_download_clicked)
        right.append(self.gufo_download_btn)
        self.gufo_download_label = Gtk.Label(label="", xalign=0)
        self.gufo_download_label.set_wrap(True)
        self.gufo_download_label.set_selectable(True)
        self.gufo_download_label.add_css_class("caption")
        self.gufo_download_label.add_css_class("dim-label")
        right.append(self.gufo_download_label)

        update_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.gufo_update_check_btn = Gtk.Button(label="Vérifier la mise à jour")
        self.gufo_update_check_btn.connect("clicked", self._on_gufo_check_update_clicked)
        self.gufo_update_apply_btn = Gtk.Button(label="Mettre à jour l'image")
        self.gufo_update_apply_btn.add_css_class("suggested-action")
        self.gufo_update_apply_btn.connect("clicked", self._on_gufo_update_clicked)
        update_row.append(self.gufo_update_check_btn)
        update_row.append(self.gufo_update_apply_btn)
        right.append(update_row)
        self.gufo_update_label = Gtk.Label(label="", xalign=0)
        self.gufo_update_label.set_wrap(True)
        self.gufo_update_label.set_selectable(True)
        self.gufo_update_label.add_css_class("caption")
        self.gufo_update_label.add_css_class("dim-label")
        right.append(self.gufo_update_label)

        self.gufo_logs_expander = Gtk.Expander(label="Journaux Gufo")
        logs_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        logs_scroll, self.gufo_logs_view, self.gufo_logs_buffer = self._make_text_view(180)
        logs_box.append(logs_scroll)
        logs_btn_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        logs_refresh_btn = Gtk.Button(label="Rafraîchir les journaux")
        logs_refresh_btn.set_halign(Gtk.Align.START)
        logs_refresh_btn.connect("clicked", lambda *_a: self._refresh_gufo_logs())
        logs_btn_row.append(logs_refresh_btn)
        logs_box.append(logs_btn_row)
        self.gufo_logs_expander.set_child(logs_box)
        self.gufo_logs_expander.connect("notify::expanded", self._on_gufo_logs_expanded)
        right.append(self.gufo_logs_expander)
        return paned

    # -------------------- Modèles NPU ---------------------------------

    def _build_npu_page(self) -> Gtk.Widget:
        self.npu_model_checks = {}
        self.npu_model_badges = {}
        self.npu_model_rows = {}
        self.npu_choice_combos = {}
        self.npu_choice_options = {}
        self.npu_choice_handlers = {}
        self.npu_choice_labels = {}
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_vexpand(True)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        box.set_margin_top(14)
        box.set_margin_bottom(18)
        box.set_margin_start(18)
        box.set_margin_end(18)
        scroll.set_child(box)

        title = Gtk.Label(label="Modèles NPU Halogen", xalign=0)
        title.add_css_class("title-2")
        box.append(title)

        note = Gtk.Label(
            label=(
                "Cochez les modèles NPU que le launcher peut servir à la demande via le proxy "
                "8742 et les outils MCP/gateway. Cocher un modèle ne le charge pas en RAM : les "
                "fichiers restent sur disque et le worker reste éphémère (un seul modèle actif, "
                "accélérateur /dev/accel/accel0). Un modèle coché sans fichiers complets n'est pas "
                "servi tant que vous n'avez pas lancé explicitement le téléchargement."
            ),
            xalign=0,
        )
        note.set_wrap(True)
        note.add_css_class("caption")
        note.add_css_class("dim-label")
        box.append(note)

        self.npu_summary_label = Gtk.Label(label="Sélection NPU : chargement…", xalign=0)
        self.npu_summary_label.set_wrap(True)
        self.npu_summary_label.set_selectable(True)
        box.append(self.npu_summary_label)

        service_group = Adw.PreferencesGroup()
        service_group.set_title("Service NPU")
        self.npu_enabled_row = Adw.SwitchRow()
        self.npu_enabled_row.set_title("Activer les outils NPU")
        self.npu_enabled_row.set_subtitle(
            "Expose les modèles cochés, prêts et hors serveur complet (gateway /v1/models, proxy 8742, MCP)."
        )
        self.npu_enabled_row.connect("notify::active", self._on_npu_enabled_toggled)
        service_group.add(self.npu_enabled_row)
        self.npu_keep_asr_row = Adw.SwitchRow()
        self.npu_keep_asr_row.set_title("Garder le modèle ASR chaud après transcription")
        self.npu_keep_asr_row.set_subtitle(
            "Nécessite un modèle ASR coché (qwen3-asr-0.6b ou qwen3-asr-1.7b) ; libéré après le TTL keep-warm."
        )
        self.npu_keep_asr_row.connect("notify::active", self._on_npu_keep_asr_toggled)
        service_group.add(self.npu_keep_asr_row)
        self.npu_keep_tts_row = Adw.SwitchRow()
        self.npu_keep_tts_row.set_title("Garder le modèle TTS chaud après synthèse")
        self.npu_keep_tts_row.set_subtitle(
            "Nécessite un modèle TTS coché (Qwen3-TTS ou LFM3 audio) ; libéré après le TTL keep-warm. "
            "Un seul worker NPU reste actif à la fois."
        )
        self.npu_keep_tts_row.connect("notify::active", self._on_npu_keep_tts_toggled)
        service_group.add(self.npu_keep_tts_row)
        box.append(service_group)

        if self.npu_catalog:
            for label, presets in npu_mod.npu_model_groups(self.npu_catalog):
                group = Adw.PreferencesGroup()
                group.set_title(label)
                for preset in presets:
                    preset_id = str(preset["id"])
                    row = Adw.ActionRow()
                    row.set_title(preset_id)
                    subtitle = str(preset.get("label") or preset_id)
                    if preset.get("fullServerOnly"):
                        subtitle += " · serveur complet : téléchargement uniquement"
                    row.set_subtitle(subtitle)
                    if hasattr(row, "set_subtitle_lines"):
                        row.set_subtitle_lines(2)
                    check = Gtk.CheckButton()
                    check.set_valign(Gtk.Align.CENTER)
                    check.set_tooltip_text(f"Cocher {preset_id} dans la sélection NPU")
                    check.connect("toggled", self._on_npu_model_toggled, preset_id)
                    row.add_prefix(check)
                    badge = Gtk.Label(label="…")
                    badge.set_valign(Gtk.Align.CENTER)
                    badge.add_css_class("caption")
                    row.add_suffix(badge)
                    try:
                        row.set_activatable_widget(check)
                    except Exception:
                        pass
                    group.add(row)
                    self.npu_model_checks[preset_id] = check
                    self.npu_model_badges[preset_id] = badge
                    self.npu_model_rows[preset_id] = row
                box.append(group)
        else:
            catalog_error = Gtk.Label(
                label="Catalogue NPU indisponible : vérifiez catalog/npu-models.json.",
                xalign=0,
            )
            catalog_error.set_wrap(True)
            catalog_error.add_css_class("warning")
            box.append(catalog_error)

        self.npu_choices_group = Adw.PreferencesGroup()
        self.npu_choices_group.set_title("Choix par tâche")
        if hasattr(self.npu_choices_group, "set_description"):
            self.npu_choices_group.set_description(
                "Modèle utilisé par défaut par les outils (MCP, gateway) pour chaque tâche. "
                "« Automatique » applique le choix explicite s'il existe, sinon le défaut du catalogue "
                "parmi les modèles cochés."
            )
        for entry in npu_mod.NPU_TASK_CHOICES:
            task = str(entry["task"])
            combo = Adw.ComboRow()
            combo.set_title(str(entry["label"]))
            combo.set_subtitle(str(entry["hint"]))
            combo.set_model(Gtk.StringList.new(["Automatique — défaut du catalogue"]))
            combo.set_sensitive(False)
            handler_id = combo.connect("notify::selected", self._on_npu_choice_changed, task)
            self.npu_choices_group.add(combo)
            self.npu_choice_combos[task] = combo
            self.npu_choice_handlers[task] = handler_id
            self.npu_choice_options[task] = [None]
            self.npu_choice_labels[task] = ["Automatique — défaut du catalogue"]
        box.append(self.npu_choices_group)

        dl_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        dl_title = Gtk.Label(label="Téléchargement explicite", xalign=0)
        dl_title.add_css_class("heading")
        dl_box.append(dl_title)
        dl_note = Gtk.Label(
            label=(
                "Seuls les fichiers manquants des modèles cochés sont téléchargés, après confirmation. "
                "Les transferts sont reprenables (.partial + Range HTTP) et vérifiés par taille et SHA-256 "
                "avant publication dans npu/.revisions ; les dossiers de base et blackriver-checkpoints sont créés. "
                "Aucun téléchargement n'est déclenché automatiquement."
            ),
            xalign=0,
        )
        dl_note.set_wrap(True)
        dl_note.add_css_class("caption")
        dl_note.add_css_class("dim-label")
        dl_box.append(dl_note)
        dl_actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.npu_download_btn = Gtk.Button(label="Télécharger les fichiers manquants")
        self.npu_download_btn.add_css_class("suggested-action")
        self.npu_download_btn.connect("clicked", self._on_npu_download_clicked)
        self.npu_cancel_btn = Gtk.Button(label="Annuler le téléchargement")
        self.npu_cancel_btn.add_css_class("destructive-action")
        self.npu_cancel_btn.connect("clicked", self._on_npu_cancel_download_clicked)
        self.npu_cancel_btn.set_sensitive(False)
        dl_actions.append(self.npu_download_btn)
        dl_actions.append(self.npu_cancel_btn)
        dl_box.append(dl_actions)
        self.npu_progress_bar = Gtk.ProgressBar()
        self.npu_progress_bar.set_hexpand(True)
        self.npu_progress_bar.set_visible(False)
        dl_box.append(self.npu_progress_bar)
        self.npu_progress_label = Gtk.Label(label="Aucun téléchargement en cours.")
        self.npu_progress_label.set_wrap(True)
        self.npu_progress_label.set_xalign(0)
        self.npu_progress_label.set_selectable(True)
        self.npu_progress_label.add_css_class("caption")
        self.npu_progress_label.add_css_class("dim-label")
        dl_box.append(self.npu_progress_label)
        box.append(dl_box)
        return scroll

    def _ordered_npu_model_ids(self) -> list[str]:
        return [str(preset["id"]) for preset in npu_mod.npu_presets(self.npu_catalog)] if self.npu_catalog else []

    def _refresh_npu_models_sync(self) -> None:
        if not self.npu_catalog:
            self._apply_npu_data([], {})
            return
        try:
            selection = npu_mod.npu_selection(self.cfg, self.npu_catalog)
            rows = npu_mod.list_npu_models(self.cfg, self.npu_catalog, selection=selection)
        except Exception as exc:
            self.npu_summary_label.set_text(f"Sélection NPU indisponible : {exc}")
            return
        self._apply_npu_data(rows, selection)

    def _apply_npu_data(
        self,
        rows: list[dict[str, Any]],
        selection: dict[str, Any],
    ) -> None:
        self.npu_rows = list(rows or [])
        self.npu_selection = dict(selection or {})
        by_id = {str(row.get("id")): row for row in self.npu_rows}
        selection_models = set(str(m) for m in (self.npu_selection.get("models") or []))
        enabled = bool(self.npu_selection.get("enabled", True))
        keep_asr = bool(self.npu_selection.get("keep_asr"))
        keep_tts = bool(self.npu_selection.get("keep_tts"))
        self._npu_ui_syncing = True
        try:
            self.npu_enabled_row.set_active(enabled)
            self.npu_keep_asr_row.set_active(keep_asr)
            self.npu_keep_tts_row.set_active(keep_tts)
            for model_id, check in self.npu_model_checks.items():
                row = by_id.get(model_id) or {}
                check.set_active(model_id in selection_models)
                badge = self.npu_model_badges.get(model_id)
                if badge is not None:
                    if row.get("ready"):
                        if row.get("full_server_only"):
                            self._set_status(badge, "Prêt · serveur complet", "success")
                        else:
                            self._set_status(badge, "Prêt", "success")
                    else:
                        missing_count = int(row.get("missing_count") or 0)
                        missing_bytes = int(row.get("missing_bytes") or 0)
                        label = f"Manquant · {missing_count} fichier(s) · {npu_mod._format_bytes(missing_bytes)}"
                        self._set_status(badge, label, "warning")
                action_row = self.npu_model_rows.get(model_id)
                if action_row is not None and row:
                    preset = row.get("preset") or {}
                    base = str(preset.get("label") or model_id)
                    if row.get("full_server_only"):
                        base += " · serveur complet : téléchargement uniquement"
                    action_row.set_subtitle(f"{base} · {npu_mod._format_bytes(row.get('bytes') or 0)}")
            self._rebuild_npu_choices()
            selected_rows = [row for row in self.npu_rows if row.get("selected")]
            ready_selected = [row for row in selected_rows if row.get("ready")]
            missing_selected = [row for row in selected_rows if not row.get("ready")]
            missing_bytes = sum(int(row.get("missing_bytes") or 0) for row in missing_selected)
            missing_files = sum(int(row.get("missing_count") or 0) for row in missing_selected)
            summary = (
                f"Sélection : {len(selected_rows)} modèle(s) coché(s) sur {len(self.npu_rows)}"
                f" · {len(ready_selected)} prêt(s) localement"
            )
            if missing_selected:
                summary += (
                    f" · {len(missing_selected)} incomplet(s) à télécharger"
                    f" ({missing_files} fichier(s), {npu_mod._format_bytes(missing_bytes)})"
                )
            summary += f" · service NPU {'activé' if enabled else 'désactivé'}"
            summary += f" · ASR gardé chaud : {'oui' if keep_asr else 'non'}"
            summary += f" · TTS gardé chaud : {'oui' if keep_tts else 'non'}"
            if not self.npu_selection.get("explicit"):
                summary += " · sélection par défaut = modèles prêts"
            errors = list(self.npu_selection.get("errors") or [])
            if errors:
                summary += " · " + " ; ".join(str(e) for e in errors)
            self.npu_summary_label.set_text(summary)
        finally:
            self._npu_ui_syncing = False
        self._update_npu_controls()

    def _rebuild_npu_choices(self) -> None:
        presets = (
            {str(preset["id"]): preset for preset in npu_mod.npu_presets(self.npu_catalog)}
            if self.npu_catalog
            else {}
        )
        selected = [str(model) for model in (self.npu_selection.get("models") or [])]
        effective_choices = self.npu_selection.get("choices") or {}
        npu_cfg = self.cfg.get("npu") or {}
        raw_choices = npu_cfg.get("choices") if isinstance(npu_cfg.get("choices"), dict) else {}
        was_syncing = self._npu_ui_syncing
        self._npu_ui_syncing = True
        try:
            for entry in npu_mod.NPU_TASK_CHOICES:
                task = str(entry["task"])
                combo = self.npu_choice_combos.get(task)
                if combo is None:
                    continue
                candidates = [
                    model
                    for model in selected
                    if model in presets and npu_mod.npu_preset_matches_task(presets[model], task)
                ]
                effective = str(effective_choices.get(task) or "")
                # Libellé du choix automatique stable : seul le sous-titre change avec
                # l'effectif, pour ne pas remplacer le modèle du ComboRow pendant son usage.
                labels = ["Automatique — défaut du catalogue"] + [
                    f"{model} — {presets[model].get('label', model)}" for model in candidates
                ]
                configured = raw_choices.get(task)
                if isinstance(configured, str) and configured in candidates:
                    target = 1 + candidates.index(configured)
                else:
                    target = 0
                handler_id = self.npu_choice_handlers.get(task)
                if handler_id:
                    combo.handler_block(handler_id)
                try:
                    if self.npu_choice_labels.get(task) != labels:
                        combo.set_model(Gtk.StringList.new(labels))
                        self.npu_choice_labels[task] = labels
                    if int(combo.get_selected()) != target:
                        combo.set_selected(target)
                    combo.set_subtitle(f"{entry['hint']} · effectif : {effective or 'aucun'}")
                finally:
                    if handler_id:
                        combo.handler_unblock(handler_id)
                self.npu_choice_options[task] = [None] + candidates
        finally:
            self._npu_ui_syncing = was_syncing

    def _update_npu_controls(self) -> None:
        interactive = not self._busy and not self._npu_downloading
        for check in self.npu_model_checks.values():
            check.set_sensitive(interactive)
        self.npu_enabled_row.set_sensitive(interactive)
        self.npu_keep_asr_row.set_sensitive(interactive)
        self.npu_keep_tts_row.set_sensitive(interactive)
        for task, combo in self.npu_choice_combos.items():
            combo.set_sensitive(interactive and len(self.npu_choice_options.get(task, [])) > 1)
        selected_missing = [
            row for row in self.npu_rows if row.get("selected") and not row.get("ready")
        ]
        self.npu_download_btn.set_sensitive(interactive and bool(selected_missing))
        if selected_missing:
            missing_bytes = sum(int(row.get("missing_bytes") or 0) for row in selected_missing)
            self.npu_download_btn.set_tooltip_text(
                f"Télécharger explicitement les fichiers manquants des {len(selected_missing)} modèle(s) "
                f"coché(s) incomplet(s) ({npu_mod._format_bytes(missing_bytes)})"
            )
        else:
            self.npu_download_btn.set_tooltip_text(
                "Tous les modèles cochés sont prêts sur disque (ou aucun modèle coché incomplet)"
            )
        self.npu_cancel_btn.set_sensitive(bool(self._npu_downloading))
        self.npu_progress_bar.set_visible(bool(self._npu_progress_visible))

    def _apply_npu_config_patch(self, patch: dict[str, Any]) -> bool:
        npu_patch = dict(patch)
        if "models" not in npu_patch:
            if self.npu_selection:
                npu_patch["models"] = list(self.npu_selection.get("models") or [])
            else:
                current = npu_mod.npu_selection(self.cfg, self.npu_catalog) if self.npu_catalog else {"models": []}
                npu_patch["models"] = list(current.get("models") or [])
        try:
            next_cfg = npu_mod.update_npu_config(
                self.cfg, npu_patch, self.npu_catalog, save=True
            )
        except npu_mod.NpuError as error:
            self._toast(error.message)
            self._refresh_npu_models_sync()
            return False
        except Exception as error:
            self._toast(f"Enregistrement de la configuration NPU impossible : {error}")
            self._refresh_npu_models_sync()
            return False
        self.cfg = next_cfg
        self._npu_config_seq += 1
        self._refresh_npu_models_sync()
        return True

    def _on_npu_enabled_toggled(self, row: Adw.SwitchRow, _pspec: Any) -> None:
        if self._npu_ui_syncing:
            return
        self._apply_npu_config_patch({"enabled": bool(row.get_active())})

    def _on_npu_keep_asr_toggled(self, row: Adw.SwitchRow, _pspec: Any) -> None:
        if self._npu_ui_syncing:
            return
        enabled = bool(row.get_active())
        if enabled:
            selected = set(self.npu_selection.get("models") or [])
            has_asr = any(
                preset.get("task") == "asr" and str(preset["id"]) in selected
                for preset in npu_mod.npu_presets(self.npu_catalog)
            ) if self.npu_catalog else False
            if not has_asr:
                self._toast(
                    "Cochez d'abord un modèle ASR (qwen3-asr-0.6b ou qwen3-asr-1.7b) pour le garder chaud."
                )
                self._refresh_npu_models_sync()
                return
        self._apply_npu_config_patch({"keep_asr": enabled})

    def _on_npu_keep_tts_toggled(self, row: Adw.SwitchRow, _pspec: Any) -> None:
        if self._npu_ui_syncing:
            return
        enabled = bool(row.get_active())
        if enabled:
            selected = set(self.npu_selection.get("models") or [])
            has_tts = any(
                npu_mod.npu_preset_matches_task(preset, "tts") and str(preset["id"]) in selected
                for preset in npu_mod.npu_presets(self.npu_catalog)
            ) if self.npu_catalog else False
            if not has_tts:
                self._toast(
                    "Cochez d'abord un modèle TTS (qwen3-tts-0.6b-customvoice, "
                    "qwen3-tts-1.7b-customvoice ou un modèle audio LFM3) pour le garder chaud."
                )
                self._refresh_npu_models_sync()
                return
        self._apply_npu_config_patch({"keep_tts": enabled})

    def _on_npu_model_toggled(self, check: Gtk.CheckButton, model_id: str) -> None:
        if self._npu_ui_syncing:
            return
        preset = npu_mod.npu_preset(model_id, self.npu_catalog) or {}
        task = preset.get("task")
        if check.get_active() and task in ("asr", "tts"):
            self._npu_ui_syncing = True
            try:
                for other_id, other in self.npu_model_checks.items():
                    if other_id == model_id or not other.get_active():
                        continue
                    other_preset = npu_mod.npu_preset(other_id, self.npu_catalog) or {}
                    if other_preset.get("task") == task:
                        other.set_active(False)
            finally:
                self._npu_ui_syncing = False
        models = [
            mid
            for mid in self._ordered_npu_model_ids()
            if self.npu_model_checks.get(mid) is not None and self.npu_model_checks[mid].get_active()
        ]
        self._apply_npu_config_patch({"models": models})

    def _on_npu_choice_changed(self, combo: Adw.ComboRow, _pspec: Any, task: str) -> None:
        if self._npu_ui_syncing:
            return
        index = int(combo.get_selected())
        options = self.npu_choice_options.get(task) or [None]
        if index < 0 or index >= len(options):
            return
        model = options[index] or ""
        npu_cfg = self.cfg.get("npu") or {}
        raw_choices = npu_cfg.get("choices") if isinstance(npu_cfg.get("choices"), dict) else {}
        current = str(raw_choices.get(task) or "")
        if model == current:
            return
        self._apply_npu_config_patch({"choices": {task: model}})

    def _on_npu_download_clicked(self, *_args: Any) -> None:
        if self._busy or self._npu_downloading:
            return
        missing = [row for row in self.npu_rows if row.get("selected") and not row.get("ready")]
        if not missing:
            self._toast("Aucun modèle coché incomplet à télécharger.")
            return
        missing_files = sum(int(row.get("missing_count") or 0) for row in missing)
        missing_bytes = sum(int(row.get("missing_bytes") or 0) for row in missing)
        names = ", ".join(str(row["id"]) for row in missing[:6])
        if len(missing) > 6:
            names += f", … (+{len(missing) - 6})"
        body = (
            f"Modèles cochés incomplets ({len(missing)}) : {names}\n"
            f"Fichiers manquants : {missing_files} · volume estimé : {npu_mod._format_bytes(missing_bytes)}\n"
            f"Destination : {npu_mod.npu_model_dir(self.cfg)}\n\n"
            "Le téléchargement est explicite : reprise via fichiers .partial (Range HTTP), "
            "vérification taille + SHA-256 avant publication atomique dans npu/.revisions. "
            "Aucun modèle n'est chargé en RAM et aucun conteneur n'est démarré."
        )
        self._confirm(
            "Télécharger les fichiers NPU manquants ?",
            body,
            "Télécharger",
            self._start_npu_download,
        )

    def _start_npu_download(self) -> None:
        if self._busy or self._npu_downloading:
            return
        selected_ids = [
            str(row["id"]) for row in self.npu_rows if row.get("selected") and not row.get("ready")
        ]
        if not selected_ids:
            return
        cfg_snapshot = copy.deepcopy(self.cfg)
        catalog = self.npu_catalog
        try:
            task = npu_mod.NpuDownloadTask(cfg_snapshot, catalog, selected_ids)
        except Exception as error:
            self._toast(f"Préparation du téléchargement impossible : {error}")
            return
        self._npu_download_task = task
        self._npu_downloading = True
        self._npu_download_progress = task.snapshot()
        self._npu_last_download_message = ""
        self._npu_progress_visible = True
        self._set_status(self.npu_progress_label, "Préparation du téléchargement…", None)
        self.npu_progress_bar.set_fraction(0.0)
        self._update_npu_controls()

        def on_progress(snapshot: dict[str, Any]) -> None:
            GLib.idle_add(self._apply_npu_download_progress, snapshot)

        def worker() -> None:
            try:
                result = task.run(progress=on_progress)
            except Exception as error:
                result = {
                    "ok": False,
                    "cancelled": False,
                    "errors": [str(error)],
                    "models": selected_ids,
                    "models_ready": [],
                    "files_total": 0,
                    "files_done": 0,
                    "files_downloaded": 0,
                    "files_reused": 0,
                    "bytes_total": 0,
                    "bytes_done": 0,
                }
            GLib.idle_add(self._finish_npu_download, result)

        threading.Thread(target=worker, daemon=True, name="brlauncher-npu-download").start()

    def _apply_npu_download_progress(self, snapshot: dict[str, Any]) -> bool:
        if not self._npu_downloading:
            return False
        self._npu_download_progress = dict(snapshot)
        percent = max(0.0, min(100.0, float(snapshot.get("percent") or 0.0)))
        self.npu_progress_bar.set_fraction(percent / 100.0)
        phase = str(snapshot.get("phase") or "")
        detail = str(snapshot.get("detail") or "")
        text = f"{phase} — {percent:.1f}%"
        if detail:
            text += f" — {detail}"
        self._set_status(self.npu_progress_label, text, None)
        return False

    def _on_npu_cancel_download_clicked(self, *_args: Any) -> None:
        if not self._npu_downloading or self._npu_download_task is None:
            return
        self._npu_download_task.cancel()
        self.npu_cancel_btn.set_sensitive(False)
        self._set_status(
            self.npu_progress_label,
            "Annulation demandée — fichiers partiels conservés pour reprise…",
            "warning",
        )

    def _finish_npu_download(self, result: dict[str, Any]) -> bool:
        self._npu_downloading = False
        self._npu_download_task = None
        result = dict(result or {})
        self._npu_download_progress = result
        ok = bool(result.get("ok"))
        cancelled = bool(result.get("cancelled"))
        errors = [str(error) for error in (result.get("errors") or [])]
        ready = len(result.get("models_ready") or [])
        total_models = len(result.get("models") or [])
        downloaded = int(result.get("files_downloaded") or 0)
        reused = int(result.get("files_reused") or 0)
        bytes_total = float(result.get("bytes_total") or 0)
        bytes_done = float(result.get("bytes_done") or 0)
        if ok:
            fraction = 1.0
            message = (
                f"Téléchargement terminé : {downloaded} fichier(s) téléchargé(s), "
                f"{reused} déjà vérifié(s) — {ready}/{total_models} modèle(s) prêt(s)."
            )
            kind = "success"
            self._toast("Téléchargement NPU terminé")
        elif cancelled:
            fraction = min(1.0, bytes_done / bytes_total) if bytes_total > 0 else 0.0
            message = "Téléchargement NPU annulé — fichiers partiels conservés pour reprise."
            kind = "warning"
            self._toast("Téléchargement NPU annulé")
        else:
            fraction = min(1.0, bytes_done / bytes_total) if bytes_total > 0 else 0.0
            message = "Téléchargement NPU en échec : " + (
                " ; ".join(errors) if errors else "erreur inconnue"
            )
            kind = "error"
            self._toast("Téléchargement NPU en échec")
        self.npu_progress_bar.set_fraction(fraction)
        self._npu_last_download_message = message
        self._set_status(self.npu_progress_label, message, kind)
        self._refresh_npu_models_sync()
        self._start_refresh_thread()
        return False

    # ---------------------------- Riverfield ---------------------------

    @staticmethod
    def _gui_gateway_mcp_tool_result(tool: str, arguments: dict[str, Any] | None = None, *, timeout: float = 60.0) -> dict[str, Any]:
        """Appelle un outil MCP du daemon gateway (réponse brute)."""
        cfg = core.load_config()
        gw = cfg.get("gateway") or {}
        host = str(gw.get("host") or "127.0.0.1")
        if host in ("0.0.0.0", ""):
            host = "127.0.0.1"
        port = int(gw.get("mcp_port") or 8743)
        url = f"http://{host}:{port}/mcp"
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool, "arguments": arguments or {}},
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                "MCP-Protocol-Version": "2025-11-25",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                content_type = (response.headers.get("Content-Type") or "").lower()
                raw = response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as error:
            raise core.LauncherError(f"MCP gateway HTTP {error.code}") from error
        except urllib.error.URLError as error:
            raise core.LauncherError(f"MCP gateway injoignable ({url}) : {error.reason}") from error
        try:
            if "text/event-stream" in content_type:
                # Le serveur MCP bascule en SSE + keepalives pour les appels
                # longs (ex. riverfield_start) ; garder le dernier message JSON-RPC.
                message = None
                for line in raw.splitlines():
                    if not line.startswith("data:"):
                        continue
                    chunk = line[5:].strip()
                    if not chunk:
                        continue
                    try:
                        message = json.loads(chunk)
                    except Exception:
                        continue
                if message is None:
                    raise ValueError("flux SSE MCP sans événement JSON-RPC")
            else:
                message = json.loads(raw)
        except Exception as error:
            raise core.LauncherError(f"réponse MCP invalide : {error}") from error
        if isinstance(message, dict) and message.get("error"):
            raise core.LauncherError(str(message["error"].get("message") or message["error"]))
        result = message.get("result") if isinstance(message, dict) else None
        if not isinstance(result, dict):
            raise core.LauncherError("réponse MCP sans résultat")
        if result.get("isError"):
            detail = result.get("structuredContent") or {}
            message_text = detail.get("error") if isinstance(detail, dict) else ""
            if not message_text:
                content = result.get("content") or []
                message_text = content[0].get("text") if content and isinstance(content[0], dict) else "outil en erreur"
            raise core.LauncherError(str(message_text))
        return result

    @classmethod
    def _gui_gateway_mcp_call(cls, tool: str, arguments: dict[str, Any] | None = None, *, timeout: float = 60.0) -> Any:
        result = cls._gui_gateway_mcp_tool_result(tool, arguments, timeout=timeout)
        structured = result.get("structuredContent")
        if structured is not None:
            return structured
        content = result.get("content") or []
        if content and isinstance(content[0], dict) and isinstance(content[0].get("text"), str):
            try:
                return json.loads(content[0]["text"])
            except Exception:
                return {"text": content[0]["text"]}
        return {}

    @staticmethod
    def _gateway_daemon_active() -> bool:
        import brlauncher_gateway as gateway

        try:
            return bool(gateway.gateway_state(core.load_config()).get("daemon_running"))
        except Exception:
            return False

    def _build_riverfield_page(self) -> Gtk.Widget:
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_vexpand(True)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        box.set_margin_top(14)
        box.set_margin_bottom(18)
        box.set_margin_start(18)
        box.set_margin_end(18)
        scroll.set_child(box)

        title = Gtk.Label(label="Riverfield / RiverFlash", xalign=0)
        title.add_css_class("title-2")
        box.append(title)

        note = Gtk.Label(
            label=(
                "Studio média local (images, vidéos, audio, 3D) et backend natif RiverFlash. "
                "Le launcher ne démarre Freefield que s'il est absent (start.sh --on-demand), sous bail GPU exclusif, "
                "et n'arrête jamais une instance externe ni un ComfyUI externe. Les actions Démarrer/Arrêter utilisent "
                "le daemon gateway (bail GPU, préemption et reprise des jobs)."
            ),
            xalign=0,
        )
        note.set_wrap(True)
        note.add_css_class("caption")
        note.add_css_class("dim-label")
        box.append(note)

        self.rf_state_label = Gtk.Label(label="Riverfield : chargement…", xalign=0)
        self.rf_state_label.set_wrap(True)
        self.rf_state_label.set_selectable(True)
        box.append(self.rf_state_label)

        self.rf_active_label = Gtk.Label(label="", xalign=0)
        self.rf_active_label.set_wrap(True)
        self.rf_active_label.set_selectable(True)
        box.append(self.rf_active_label)

        action_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.rf_start_btn = Gtk.Button(label="Démarrer Riverfield")
        self.rf_start_btn.add_css_class("suggested-action")
        self.rf_start_btn.connect("clicked", self._on_rf_start_clicked)
        self.rf_stop_btn = Gtk.Button(label="Arrêter Riverfield")
        self.rf_stop_btn.add_css_class("destructive-action")
        self.rf_stop_btn.connect("clicked", self._on_rf_stop_clicked)
        self.rf_open_studio_btn = Gtk.Button(label="Ouvrir le studio")
        self.rf_open_studio_btn.connect("clicked", self._on_rf_open_clicked, "studio")
        self.rf_open_console_btn = Gtk.Button(label="Ouvrir la console")
        self.rf_open_console_btn.connect("clicked", self._on_rf_open_clicked, "console")
        self.rf_spinner = Gtk.Spinner()
        self.rf_spinner.set_visible(False)
        self.rf_spinner.set_valign(Gtk.Align.CENTER)
        for widget in (
            self.rf_start_btn,
            self.rf_stop_btn,
            self.rf_open_studio_btn,
            self.rf_open_console_btn,
            self.rf_spinner,
        ):
            action_box.append(widget)
        box.append(action_box)

        self.rf_op_label = Gtk.Label(label="Aucune opération Riverfield en cours.", xalign=0)
        self.rf_op_label.set_wrap(True)
        self.rf_op_label.set_selectable(True)
        self.rf_op_label.add_css_class("caption")
        self.rf_op_label.add_css_class("dim-label")
        box.append(self.rf_op_label)

        self.rf_urls_label = Gtk.Label(label="", xalign=0)
        self.rf_urls_label.set_wrap(True)
        self.rf_urls_label.set_selectable(True)
        self.rf_urls_label.add_css_class("caption")
        box.append(self.rf_urls_label)

        # -- keep-warm ------------------------------------------------------
        kw_group = Adw.PreferencesGroup()
        kw_group.set_title("Keep-warm de la stack possédée")
        kw_group.set_description(
            "Après un usage réussi, la stack possédée par le launcher et son bail GPU restent chauds jusqu'à expiration du TTL. "
            "Une instance externe n'est jamais arrêtée et ne retient pas le bail. Si une requête LLM ou un autre bail attend, "
            "la stack possédée inactive est parquée proprement avant de libérer le GPU."
        )
        self.rf_keep_warm_row = Adw.SwitchRow()
        self.rf_keep_warm_row.set_title("Garder Riverfield chaud après usage")
        self.rf_keep_warm_row.set_subtitle("TTL configurable ; actif uniquement pour une stack possédée sous bail")
        self.rf_keep_warm_row.connect("notify::active", self._on_rf_keep_warm_toggled)
        kw_group.add(self.rf_keep_warm_row)
        self.rf_keep_warm_ttl_row = Adw.SpinRow.new_with_range(5, 86400, 30)
        self.rf_keep_warm_ttl_row.set_title("TTL keep-warm (secondes)")
        self.rf_keep_warm_ttl_row.set_subtitle("5 à 86400 s ; utilisé au prochain armement ou immédiatement si la stack est chaude")
        try:
            self.rf_keep_warm_ttl_row.set_digits(0)
        except Exception:
            pass
        self.rf_keep_warm_ttl_row.connect("notify::value", self._on_rf_keep_warm_ttl_changed)
        kw_group.add(self.rf_keep_warm_ttl_row)
        box.append(kw_group)

        # -- workflows ------------------------------------------------------
        wf_title = Gtk.Label(label="Workflows Riverfield", xalign=0)
        wf_title.add_css_class("heading")
        box.append(wf_title)
        wf_note = Gtk.Label(
            label=(
                "Découverte en lecture seule via le MCP Riverfield, sans rendu. La stack doit être lancée "
                "(la découverte ne démarre volontairement aucun moteur depuis cette page)."
            ),
            xalign=0,
        )
        wf_note.set_wrap(True)
        wf_note.add_css_class("caption")
        wf_note.add_css_class("dim-label")
        box.append(wf_note)
        wf_controls = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self._rf_modalities = ["", "image", "video", "audio", "text"]
        self.rf_workflow_modality = Gtk.DropDown.new_from_strings(
            ["Toutes modalités", "Image", "Vidéo", "Audio", "Texte"]
        )
        self.rf_workflows_btn = Gtk.Button(label="Charger les workflows")
        self.rf_workflows_btn.connect("clicked", self._on_rf_workflows_clicked)
        wf_controls.append(self.rf_workflow_modality)
        wf_controls.append(self.rf_workflows_btn)
        box.append(wf_controls)
        self.rf_workflows_status = Gtk.Label(label="Workflows non chargés.", xalign=0)
        self.rf_workflows_status.set_wrap(True)
        self.rf_workflows_status.set_selectable(True)
        self.rf_workflows_status.add_css_class("caption")
        self.rf_workflows_status.add_css_class("dim-label")
        box.append(self.rf_workflows_status)
        wf_scroll, self.rf_workflows_view, self.rf_workflows_buffer = self._make_text_view(140)
        box.append(wf_scroll)

        # -- jobs -----------------------------------------------------------
        jobs_title = Gtk.Label(label="Jobs RiverFlash (actif et historique)", xalign=0)
        jobs_title.add_css_class("heading")
        box.append(jobs_title)
        jobs_scroll, self.rf_jobs_view, self.rf_jobs_buffer = self._make_text_view(110)
        box.append(jobs_scroll)

        # -- inventory ------------------------------------------------------
        inv_title = Gtk.Label(label="Inventaire des apps et modèles (lecture seule, aucun téléchargement)", xalign=0)
        inv_title.add_css_class("heading")
        box.append(inv_title)
        self.rf_inventory_summary = Gtk.Label(label="Inventaire en cours de chargement…", xalign=0)
        self.rf_inventory_summary.set_wrap(True)
        self.rf_inventory_summary.set_selectable(True)
        box.append(self.rf_inventory_summary)
        inv_scroll, self.rf_inventory_view, self.rf_inventory_buffer = self._make_text_view(230)
        box.append(inv_scroll)
        return scroll

    def _update_riverfield_detail(self) -> None:
        if not hasattr(self, "rf_state_label"):
            return
        rf = self.riverflash_status or {}
        gw = self.gateway_status or {}
        daemon_running = bool(gw.get("daemon_running"))
        ff = rf.get("freefield") or {}
        urls = rf.get("urls") or {}
        kw = rf.get("keep_warm") or {}
        if not rf or rf.get("error"):
            message = "Riverfield : " + (f"état indisponible ({rf.get('error')})" if rf.get("error") else "en cours de chargement…")
            self._set_status(self.rf_state_label, message, "warning" if rf.get("error") else None)
            self._set_status(self.rf_active_label, "", None)
            self.rf_urls_label.set_text("")
            self._set_rf_controls(daemon_running=False, ff={}, gw={}, busy=self._busy)
            return

        running = bool(ff.get("running"))
        mcp_ok = bool(ff.get("mcp_ok"))
        owned = bool(ff.get("owned"))
        external = bool(ff.get("external"))
        lease = (rf.get("lease") or {}).get("lease")
        lines = [
            "Stack Riverfield : "
            + ("lancée" if running else "arrêtée")
            + f" · MCP sain={'oui' if mcp_ok else 'non'} · possédée par le launcher={'oui' if owned else 'non'}"
            + (" · instance externe (jamais arrêtée)" if external else ""),
            f"Daemon gateway : {'actif' if daemon_running else 'inactif'}"
            + (f" · bail GPU : {lease.get('owner')} ({lease.get('label') or '—'}, {lease.get('state') or '—'})" if isinstance(lease, dict) else " · aucun bail GPU"),
        ]
        if kw.get("enabled"):
            if kw.get("active"):
                kw_text = f"actif · reste {kw.get('remaining_s')} s · jusqu'à {kw.get('until')}"
            else:
                kw_text = "armé à la prochaine utilisation réussie"
        else:
            kw_text = "désactivé"
        lines.append(f"Keep-warm : {kw_text} (TTL {kw.get('ttl_s', rf.get('keep_warm_ttl_s', '—'))} s)")
        comfy = rf.get("comfyui") or {}
        lines.append(
            f"ComfyUI : {'en écoute' if comfy.get('running') else 'arrêté'} sur le port {comfy.get('port', '—')} "
            f"(racine {comfy.get('root') or '—'}) · binaire RiverFlash présent={'oui' if rf.get('riverflash_bin_present') else 'non'}"
        )
        kind = "success" if mcp_ok else ("warning" if running else None)
        self._set_status(self.rf_state_label, "\n".join(lines), kind)

        self.rf_urls_label.set_text(
            "URLs — studio : {studio} · console : {console} · MCP : {mcp} · ComfyUI : {comfyui}".format(
                studio=urls.get("studio") or "—",
                console=urls.get("console") or "—",
                mcp=urls.get("mcp") or rf.get("mcp_url") or "—",
                comfyui=urls.get("comfyui") or "—",
            )
        )

        active = rf.get("active")
        if isinstance(active, dict):
            active_text = (
                f"Rendu actif : {active.get('job_id') or active.get('id')} · workflow={active.get('workflow_id') or '—'} "
                f"· statut={active.get('status')} · phase={active.get('phase')}"
            )
            if active.get("error"):
                active_text += f" · erreur={active.get('error')}"
            self._set_status(self.rf_active_label, active_text, "warning")
        else:
            self._set_status(self.rf_active_label, "Rendu actif : aucun.", None)

        job_lines: list[str] = []
        if isinstance(active, dict):
            job_lines.append(
                f"ACTIF  {active.get('job_id') or active.get('id')}  {active.get('status')}/{active.get('phase')}  "
                f"{active.get('workflow_id') or '—'}"
            )
        for job in (rf.get("jobs") or [])[:8]:
            if not isinstance(job, dict):
                continue
            line = (
                f"{str(job.get('status') or '?'):10s} {job.get('job_id') or job.get('id')}  "
                f"{job.get('workflow_id') or '—'}  démarré {job.get('created_at') or '—'}"
            )
            if job.get("error"):
                line += f"  erreur={str(job.get('error'))[:120]}"
            job_lines.append(line)
        jobs_text = "\n".join(job_lines) if job_lines else "(aucun job récent)"
        if jobs_text != self._rf_jobs_text:
            self._rf_jobs_text = jobs_text
            self.rf_jobs_buffer.set_text(jobs_text)

        summary = rf.get("apps_summary") or {}
        inv_lines: list[str] = []
        if not summary.get("total"):
            inv_lines.append("Aucune app publique détectée dans le dossier Freefield (apps/*/app.json).")
        else:
            inv_lines.append(
                f"Applications publiques prêtes : {summary.get('ready', 0)}/{summary.get('total', 0)} "
                f"(binaire RiverFlash et modèles requis présents) · sections : "
                + ", ".join(f"{k}={v}" for k, v in (summary.get("sections") or {}).items())
            )
        models = rf.get("models") or {}
        for name, bucket in models.items():
            if not isinstance(bucket, dict):
                continue
            root = bucket.get("root") or "—"
            m_req = bucket.get("missing_required") or []
            m_opt = bucket.get("missing_optional") or []
            inv_lines.append(
                f"Modèles {name} : {bucket.get('required_present', 0)}/{bucket.get('required_total', 0)} requis présents "
                f"({bucket.get('optional_total', 0)} optionnels) — racine {root}"
            )
            if m_req:
                inv_lines.append("  requis manquants : " + ", ".join(m_req[:12]) + (" …" if len(m_req) > 12 else ""))
            if m_opt:
                inv_lines.append("  optionnels manquants : " + ", ".join(m_opt[:12]) + (" …" if len(m_opt) > 12 else ""))
        if rf.get("apps"):
            inv_lines.append("")
            for app in rf.get("apps") or []:
                if not isinstance(app, dict):
                    continue
                mark = "PRÊTE" if app.get("ready") else "  -  "
                backend = "riverflash" if app.get("riverflash") else "comfyui"
                draft = " [draft]" if app.get("draft") else ""
                line = (
                    f"{mark} {str(app.get('id') or '?'):28s} {str(app.get('section') or ''):8s} "
                    f"{backend:10s} {app.get('models_available', 0)}/{app.get('models_total', 0)} modèles{draft}"
                )
                missing = app.get("missing_required") or []
                if missing:
                    line += " — manquants : " + ", ".join(missing[:4]) + (" …" if len(missing) > 4 else "")
                inv_lines.append(line)
        inventory_text = "\n".join(inv_lines)
        if summary.get("total"):
            self.rf_inventory_summary.set_text(
                f"{summary.get('ready', 0)}/{summary.get('total', 0)} applications prêtes · "
                f"binaire RiverFlash {'présent' if summary.get('bin_present') else 'absent'} · "
                "aucun téléchargement déclenché depuis cette page."
            )
        else:
            self.rf_inventory_summary.set_text("Inventaire des apps indisponible (dossier apps absent).")
        if inventory_text != self._rf_inventory_text:
            self._rf_inventory_text = inventory_text
            self.rf_inventory_buffer.set_text(inventory_text)

        # Synchroniser keep-warm sans rappeler les handlers.
        self._rf_ui_syncing = True
        try:
            self.rf_keep_warm_row.set_active(bool(kw.get("enabled")))
            try:
                ttl_value = float(kw.get("ttl_s") or rf.get("keep_warm_ttl_s") or 600)
            except (TypeError, ValueError):
                ttl_value = 600.0
            if abs(float(self.rf_keep_warm_ttl_row.get_value()) - ttl_value) >= 0.5:
                self.rf_keep_warm_ttl_row.set_value(ttl_value)
        finally:
            self._rf_ui_syncing = False
        self._set_rf_controls(daemon_running=daemon_running, ff=ff, gw=gw, busy=self._busy)

    def _set_rf_controls(self, *, daemon_running: bool, ff: dict[str, Any], gw: dict[str, Any], busy: bool) -> None:
        if not hasattr(self, "rf_start_btn"):
            return
        running = bool(ff.get("running"))
        mcp_ok = bool(ff.get("mcp_ok"))
        owned = bool(ff.get("owned"))
        self.rf_start_btn.set_sensitive(bool(daemon_running and not busy and not mcp_ok and not running))
        if not daemon_running:
            self.rf_start_btn.set_tooltip_text("Démarrez d'abord le daemon gateway (onglet Gateway / NPU) pour orchestrer le bail GPU")
        elif running:
            self.rf_start_btn.set_tooltip_text("Une instance Riverfield est déjà en écoute (externe ou possédée)")
        else:
            self.rf_start_btn.set_tooltip_text("Démarrer la stack Riverfield possédée sous bail GPU exclusif")
        self.rf_stop_btn.set_sensitive(bool(owned and not busy))
        self.rf_stop_btn.set_tooltip_text(
            "Arrêter la stack Riverfield possédée par le launcher et libérer son bail GPU"
            if owned
            else "Aucune instance possédée par le launcher à arrêter (une instance externe n'est jamais arrêtée)"
        )
        self.rf_open_studio_btn.set_sensitive(bool(running))
        self.rf_open_console_btn.set_sensitive(bool(running))
        can_workflows = bool(daemon_running and mcp_ok and not busy)
        self.rf_workflows_btn.set_sensitive(can_workflows)
        if not daemon_running:
            self.rf_workflows_btn.set_tooltip_text("Le daemon gateway est requis pour interroger le MCP Riverfield")
        elif not mcp_ok:
            self.rf_workflows_btn.set_tooltip_text("Démarrez la stack Riverfield pour charger les workflows")
        else:
            self.rf_workflows_btn.set_tooltip_text("Découvrir les workflows Riverfield via le MCP (lecture seule)")
        self.rf_keep_warm_row.set_sensitive(not busy)
        self.rf_keep_warm_ttl_row.set_sensitive(not busy)

    # ---------------------------- Harness DSH --------------------------

    def _build_harness_page(self) -> Gtk.Widget:
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_vexpand(True)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        box.set_margin_top(14)
        box.set_margin_bottom(18)
        box.set_margin_start(18)
        box.set_margin_end(18)
        scroll.set_child(box)

        title = Gtk.Label(label="Harness DSH", xalign=0)
        title.add_css_class("title-2")
        box.append(title)

        note = Gtk.Label(
            label=(
                "DeepSeek Harness (DSH) : interface web locale autonome (port 3080), sans bail GPU. "
                "Le launcher la démarre par la commande `node` directe (équivalente à `pnpm dsh web`, "
                "sans l'avertissement d'engine pnpm), détachée de cette fenêtre. Le port 3080 ne "
                "conflitte avec aucun port BlackRiver, et une instance déjà en écoute n'est jamais "
                "doublée ni arrêtée sans consentement."
            ),
            xalign=0,
        )
        note.set_wrap(True)
        note.add_css_class("caption")
        note.add_css_class("dim-label")
        box.append(note)

        self.harness_state_label = Gtk.Label(label="DSH : chargement…", xalign=0)
        self.harness_state_label.set_wrap(True)
        self.harness_state_label.set_selectable(True)
        box.append(self.harness_state_label)

        self.harness_url_label = Gtk.Label(label="URL : —", xalign=0)
        self.harness_url_label.set_wrap(True)
        self.harness_url_label.set_selectable(True)
        self.harness_url_label.add_css_class("caption")
        box.append(self.harness_url_label)

        action_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.harness_start_btn = Gtk.Button(label="Démarrer DSH")
        self.harness_start_btn.add_css_class("suggested-action")
        self.harness_start_btn.connect("clicked", self._on_harness_start_clicked)
        self.harness_stop_btn = Gtk.Button(label="Arrêter DSH")
        self.harness_stop_btn.add_css_class("destructive-action")
        self.harness_stop_btn.connect("clicked", self._on_harness_stop_clicked)
        self.harness_open_btn = Gtk.Button(label="Ouvrir l'interface")
        self.harness_open_btn.connect("clicked", self._on_harness_open_clicked)
        self.harness_spinner = Gtk.Spinner()
        self.harness_spinner.set_visible(False)
        self.harness_spinner.set_valign(Gtk.Align.CENTER)
        for widget in (
            self.harness_start_btn,
            self.harness_stop_btn,
            self.harness_open_btn,
            self.harness_spinner,
        ):
            action_box.append(widget)
        box.append(action_box)

        self.harness_op_label = Gtk.Label(label="Aucune opération DSH en cours.", xalign=0)
        self.harness_op_label.set_wrap(True)
        self.harness_op_label.set_selectable(True)
        self.harness_op_label.add_css_class("caption")
        self.harness_op_label.add_css_class("dim-label")
        box.append(self.harness_op_label)

        update_group = Adw.PreferencesGroup()
        update_group.set_title("Mise à jour de DSH")
        update_group.set_description(
            "Exécute `git pull --ff-only` puis `pnpm install` dans le dépôt DSH. DSH est arrêté "
            "pendant la mise à jour puis reste arrêté (relancez-le manuellement). La configuration "
            "utilisateur ~/.dsh (profils, sessions) est hors dépôt et donc préservée."
        )
        update_row = Adw.ActionRow()
        update_row.set_title("Mettre à jour depuis GitHub")
        self.harness_update_btn = Gtk.Button(label="Mettre à jour")
        self.harness_update_btn.connect("clicked", self._on_harness_update_clicked)
        update_row.add_suffix(self.harness_update_btn)
        update_group.add(update_row)
        box.append(update_group)

        output_title = Gtk.Label(label="Sortie (démarrage / mise à jour)", xalign=0)
        output_title.add_css_class("heading")
        box.append(output_title)
        output_scroll, self.harness_output_view, self.harness_output_buffer = self._make_text_view(180)
        self.harness_output_buffer.set_text(
            "Les sorties de démarrage et de mise à jour de DSH s'afficheront ici."
        )
        box.append(output_scroll)

        return scroll

    def _update_harness_detail(self) -> None:
        if not hasattr(self, "harness_state_label"):
            return
        st = self.harness_status or {}
        if not st.get("ok", True):
            self.harness_state_label.set_text(
                f"DSH : état indisponible ({st.get('error')})"
            )
        elif st.get("running"):
            if st.get("owned"):
                self.harness_state_label.set_text(
                    f"DSH : en cours — instance possédée par le launcher "
                    f"(PID {st.get('pid')}, port {st.get('port')})."
                )
            else:
                pid = st.get("pid")
                suffix = f" (PID {pid})" if pid else ""
                self.harness_state_label.set_text(
                    f"DSH : instance externe en écoute sur le port {st.get('port')}{suffix} — "
                    "ni doublée ni arrêtée par le launcher."
                )
        else:
            self.harness_state_label.set_text("DSH : arrêté.")
        url = st.get("url")
        self.harness_url_label.set_text(
            f"URL : {url}" if url else "URL : capturée au démarrage par le launcher (token inclus)."
        )
        self._set_harness_controls(busy=self._busy)

    def _set_harness_controls(self, *, busy: bool) -> None:
        if not hasattr(self, "harness_start_btn"):
            return
        st = self.harness_status or {}
        running = bool(st.get("running"))
        owned = bool(st.get("owned"))
        has_url = bool(st.get("url"))
        self.harness_start_btn.set_sensitive(bool(not running and not busy))
        if running:
            self.harness_start_btn.set_tooltip_text(
                "Une instance DSH est déjà en écoute (externe ou possédée)"
            )
        else:
            self.harness_start_btn.set_tooltip_text(
                "Démarrer l'interface web DSH (port 3080), détachée de cette fenêtre"
            )
        self.harness_stop_btn.set_sensitive(bool(owned and not busy))
        self.harness_stop_btn.set_tooltip_text(
            "Arrêter l'instance DSH possédée par le launcher"
            if owned
            else "Aucune instance possédée par le launcher à arrêter (une instance externe ne l'est pas)"
        )
        self.harness_open_btn.set_sensitive(bool(running and has_url and not busy))
        self.harness_open_btn.set_tooltip_text(
            "Ouvrir l'interface web DSH dans le navigateur"
            if (running and has_url)
            else "Disponible quand DSH est démarré par le launcher (URL + token capturée)"
        )
        self.harness_update_btn.set_sensitive(bool(not busy))
        self.harness_update_btn.set_tooltip_text(
            "git pull --ff-only puis pnpm install dans le dépôt DSH (DSH est arrêté pendant la mise à jour)"
        )

    def _set_harness_output(self, text: str) -> None:
        if hasattr(self, "harness_output_buffer"):
            self.harness_output_buffer.set_text(text)

    def _on_harness_uri_launched(self, launcher: Any, result: Any) -> None:
        try:
            launcher.launch_finish(result)
        except Exception as exc:
            self._toast(f"Ouverture impossible : {exc}")

    def _on_harness_start_clicked(self, *_args: Any) -> None:
        if self._busy:
            return
        if (self.harness_status or {}).get("running"):
            return
        self._confirm(
            "Démarrer DSH ?",
            "L'interface web DSH sera démarrée (process `node` direct, équivalent de `pnpm dsh web`) "
            "sur le port 3080, détachée de cette fenêtre. Aucun bail GPU n'est requis et aucun "
            "autre engine n'est impacté.",
            "Démarrer",
            self._do_harness_start,
        )

    def _do_harness_start(self) -> None:
        self._set_busy(True)
        self._set_status(self.harness_op_label, "Démarrage de DSH (interface web, port 3080)…", None)

        def work() -> Any:
            import brlauncher_harness as harness

            return harness.HarnessManager(copy.deepcopy(self.cfg)).start()

        def done(result: Any) -> None:
            result = result if isinstance(result, dict) else {}
            if result.get("already_running"):
                if result.get("owned"):
                    message = "DSH est déjà en cours (instance possédée par le launcher)."
                else:
                    message = (
                        f"Une instance DSH externe écoute déjà sur le port {result.get('port')} ; "
                        "elle n'est ni doublée ni arrêtée."
                    )
                self._set_status(self.harness_op_label, message, "success")
                self._toast("DSH déjà en cours")
            elif result.get("started"):
                self._set_status(
                    self.harness_op_label,
                    f"DSH démarré (PID {result.get('pid')}). Interface : {result.get('url')}",
                    "success",
                )
                self._set_harness_output(
                    f"DSH démarré (PID {result.get('pid')}).\n\nURL : {result.get('url')}\n"
                )
                self._toast("DSH démarré")
            else:
                self._set_status(
                    self.harness_op_label, f"Échec du démarrage : {result.get('error')}", "error"
                )
                if result.get("log_tail"):
                    self._set_harness_output(result["log_tail"])
                self._toast("Démarrage DSH échoué")

        self._run_worker(work, done, self.harness_op_label)

    def _on_harness_stop_clicked(self, *_args: Any) -> None:
        if self._busy:
            return
        if not (self.harness_status or {}).get("owned"):
            return
        self._confirm(
            "Arrêter DSH ?",
            "L'instance DSH possédée par le launcher sera arrêtée (SIGTERM puis SIGKILL). "
            "Une instance externe n'est jamais arrêtée.",
            "Arrêter",
            self._do_harness_stop,
            destructive=True,
        )

    def _do_harness_stop(self) -> None:
        self._set_busy(True)
        self._set_status(self.harness_op_label, "Arrêt de DSH…", None)

        def work() -> Any:
            import brlauncher_harness as harness

            return harness.HarnessManager(copy.deepcopy(self.cfg)).stop()

        def done(result: Any) -> None:
            result = result if isinstance(result, dict) else {}
            if result.get("stopped"):
                self._set_status(self.harness_op_label, "DSH arrêté.", "success")
                self._toast("DSH arrêté")
            else:
                self._set_status(
                    self.harness_op_label, f"DSH : {result.get('reason')}.", "success"
                )

        self._run_worker(work, done, self.harness_op_label)

    def _on_harness_open_clicked(self, *_args: Any) -> None:
        st = self.harness_status or {}
        url = st.get("url")
        if not url:
            self._toast(
                "URL DSH indisponible — une instance externe imprime son token dans son terminal"
            )
            return
        try:
            launcher = Gtk.UriLauncher.new(str(url))
            launcher.launch(self.window, None, self._on_harness_uri_launched)
        except Exception:
            import webbrowser

            try:
                if webbrowser.open(str(url), new=2):
                    self._toast(f"Ouvert : {url}")
                else:
                    self._toast(f"URL : {url}")
            except Exception as exc:
                self._toast(f"Ouverture impossible : {exc}")

    def _on_harness_update_clicked(self, *_args: Any) -> None:
        if self._busy:
            return
        self._confirm(
            "Mettre DSH à jour ?",
            "`git pull --ff-only` puis `pnpm install` seront exécutés dans le dépôt DSH. "
            "DSH sera arrêté pendant la mise à jour, puis restera arrêté (relancez-le manuellement). "
            "La configuration ~/.dsh est préservée.",
            "Mettre à jour",
            self._do_harness_update,
        )

    def _do_harness_update(self) -> None:
        self._set_busy(True)
        self._set_status(
            self.harness_op_label,
            "Mise à jour de DSH (git pull --ff-only + pnpm install)…",
            None,
        )

        def work() -> Any:
            import brlauncher_harness as harness

            return harness.HarnessManager(copy.deepcopy(self.cfg)).update()

        def done(result: Any) -> None:
            result = result if isinstance(result, dict) else {}
            lines: list[str] = []
            if result.get("stopped"):
                lines.append(f"DSH arrêté ({result.get('stop_reason')}).")
            git = result.get("git") or {}
            lines.append(f"== git pull --ff-only (code {git.get('returncode')}) ==")
            lines.append(git.get("output_tail") or "(pas de sortie)")
            pnpm = result.get("pnpm") or {}
            if pnpm:
                lines.append("")
                lines.append(f"== pnpm install (code {pnpm.get('returncode')}) ==")
                lines.append(pnpm.get("output_tail") or "(pas de sortie)")
            if result.get("error"):
                lines.append("")
                lines.append(f"Erreur : {result.get('error')}")
            self._set_harness_output("\n".join(lines))
            if result.get("ok"):
                self._set_status(
                    self.harness_op_label,
                    "Mise à jour terminée. DSH est arrêté — relancez-le avec « Démarrer DSH ».",
                    "success",
                )
                self._toast("DSH mis à jour")
            else:
                self._set_status(
                    self.harness_op_label, f"Échec de la mise à jour : {result.get('error')}", "error"
                )
                self._toast("Mise à jour DSH échouée")

        self._run_worker(work, done, self.harness_op_label)

    # -------------------- Gateway / NPU / RiverFlash -------------------

    def _build_services_page(self) -> Gtk.Widget:
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_vexpand(True)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        box.set_margin_top(14)
        box.set_margin_bottom(18)
        box.set_margin_start(18)
        box.set_margin_end(18)
        scroll.set_child(box)

        title = Gtk.Label(label="Gateway résident, NPU et RiverFlash", xalign=0)
        title.add_css_class("title-2")
        box.append(title)

        note = Gtk.Label(
            label=(
                "Le daemon unifié expose le gateway OpenAI-compatible (8740), le proxy NPU "
                "(8742) et le serveur MCP (8743). Les boutons manuels Halogen et DeepRiver "
                "restent disponibles dans leurs onglets respectifs ; le gateway orchestre "
                "aussi le chargement/déchargement à la demande et le bail GPU exclusif "
                "pour RiverFlash."
            ),
            xalign=0,
        )
        note.set_wrap(True)
        note.add_css_class("caption")
        note.add_css_class("dim-label")
        box.append(note)

        self.gw_state_label = Gtk.Label(label="Daemon : chargement…", xalign=0)
        self.gw_state_label.set_wrap(True)
        self.gw_state_label.set_selectable(True)
        box.append(self.gw_state_label)

        self.gw_llm_label = Gtk.Label(label="", xalign=0)
        self.gw_llm_label.set_wrap(True)
        self.gw_llm_label.set_selectable(True)
        box.append(self.gw_llm_label)

        self.gw_npu_label = Gtk.Label(label="", xalign=0)
        self.gw_npu_label.set_wrap(True)
        self.gw_npu_label.set_selectable(True)
        box.append(self.gw_npu_label)

        self.gw_mcp_label = Gtk.Label(label="", xalign=0)
        self.gw_mcp_label.set_wrap(True)
        self.gw_mcp_label.set_selectable(True)
        box.append(self.gw_mcp_label)

        self.gw_rf_label = Gtk.Label(label="", xalign=0)
        self.gw_rf_label.set_wrap(True)
        self.gw_rf_label.set_selectable(True)
        box.append(self.gw_rf_label)

        action_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.gw_start_btn = Gtk.Button(label="Démarrer le daemon")
        self.gw_start_btn.add_css_class("suggested-action")
        self.gw_start_btn.connect("clicked", self._on_gw_start_clicked)
        self.gw_stop_btn = Gtk.Button(label="Arrêter le daemon")
        self.gw_stop_btn.add_css_class("destructive-action")
        self.gw_stop_btn.connect("clicked", self._on_gw_stop_clicked)
        self.gw_spinner = Gtk.Spinner()
        self.gw_spinner.set_visible(False)
        self.gw_spinner.set_valign(Gtk.Align.CENTER)
        action_box.append(self.gw_start_btn)
        action_box.append(self.gw_stop_btn)
        action_box.append(self.gw_spinner)
        box.append(action_box)

        self.gw_op_label = Gtk.Label(label="Aucune opération en cours.", xalign=0)
        self.gw_op_label.set_wrap(True)
        self.gw_op_label.set_selectable(True)
        self.gw_op_label.add_css_class("caption")
        self.gw_op_label.add_css_class("dim-label")
        box.append(self.gw_op_label)

        paths = Gtk.Label(
            label=(
                "Les moteurs Halogen/DeepRiver restent pilotables manuellement (boutons Démarrer/Arrêter "
                "dans leurs onglets). L'arrêt du daemon libère le bail GPU du launcher et arrête le worker "
                "NPU possédé ; Freefield n'est arrêté que si le launcher l'a démarré."
            ),
            xalign=0,
        )
        paths.set_wrap(True)
        paths.add_css_class("caption")
        paths.add_css_class("dim-label")
        box.append(paths)
        return scroll

    def _update_services_detail(self) -> None:
        gw = self.gateway_status or {}
        if not gw:
            self._set_status(self.gw_state_label, "Daemon : état en cours de chargement…", None)
            return
        running = bool(gw.get("daemon_running"))
        lines = [
            "Daemon gateway : "
            + (f"actif (pid {gw.get('pid')})" if running else "inactif"),
            f"LLM : {gw.get('gateway_base_url')}/v1 · MCP : http://127.0.0.1:{gw.get('mcp_port')}/mcp · NPU : http://127.0.0.1:{gw.get('npu_port')}",
        ]
        if gw.get("stale_state"):
            lines.append("État enregistré obsolète (PID absent ou identité différente).")
        self._set_status(
            self.gw_state_label,
            "\n".join(lines),
            "success" if running else None,
        )

        llm = gw.get("llm") if isinstance(gw.get("llm"), dict) else None
        if llm:
            lease = llm.get("lease") or {}
            llm_lines = [
                f"Gateway LLM : phase={llm.get('phase')} · modèle actif={llm.get('active_model') or 'aucun'} · "
                f"en cours={llm.get('in_flight')} · TTL idle={llm.get('idle_ttl_s')}s",
            ]
            if lease:
                llm_lines.append(
                    f"Bail GPU : owner={lease.get('owner')} · label={lease.get('label')} · état={lease.get('state')}"
                )
            self._set_status(self.gw_llm_label, "\n".join(llm_lines), None)
        elif running:
            self._set_status(self.gw_llm_label, "Gateway LLM : /health indisponible.", "warning")
        else:
            self._set_status(self.gw_llm_label, "Gateway LLM : daemon inactif.", None)

        npu = gw.get("npu") if isinstance(gw.get("npu"), dict) else None
        if npu:
            host = npu.get("host") or {}
            prepared = npu.get("prepared_models") or []
            served = npu.get("served_models") or []
            selection = npu.get("selection") or {}
            npu_lines = [
                f"NPU : prêt={bool(npu.get('ready'))} · phase={npu.get('phase')} · "
                f"modèle actif={npu.get('active_model') or 'aucun'} · "
                f"keep-warm={', '.join(npu.get('keep_warm') or []) or '—'}",
                f"Sélection NPU : {len(selection.get('models') or [])} coché(s) · service "
                f"{'activé' if selection.get('enabled', True) else 'désactivé'} · modèles servis : "
                f"{len(served)}"
                + (f" ({', '.join(served[:8])}{'…' if len(served) > 8 else ''})" if served else ""),
                f"Modèles NPU préparés localement : {len(prepared)}"
                + (f" ({', '.join(prepared[:8])}{'…' if len(prepared) > 8 else ''})" if prepared else ""),
            ]
            if host.get("issues"):
                npu_lines.append("Problèmes NPU : " + " ; ".join(str(i) for i in host["issues"]))
            self._set_status(self.gw_npu_label, "\n".join(npu_lines), None if host.get("ready") else "warning")
        elif running:
            self._set_status(self.gw_npu_label, "Proxy NPU : /health indisponible.", "warning")
        else:
            self._set_status(self.gw_npu_label, "Proxy NPU : daemon inactif.", None)

        mcp = gw.get("mcp") if isinstance(gw.get("mcp"), dict) else None
        if mcp:
            self._set_status(
                self.gw_mcp_label,
                f"Serveur MCP : ok={bool(mcp.get('ok'))} · protocole={mcp.get('protocol')} · outils={mcp.get('tools')}",
                None,
            )
        elif running:
            self._set_status(self.gw_mcp_label, "Serveur MCP : /health indisponible.", "warning")
        else:
            self._set_status(self.gw_mcp_label, "Serveur MCP : daemon inactif.", None)

        rf = self.riverflash_status or {}
        ff = rf.get("freefield") or {}
        rf_lines = [
            f"Freefield : lancé={bool(ff.get('running'))} · MCP sain={bool(ff.get('mcp_ok'))} · "
            f"possédé={bool(ff.get('owned'))} · externe={bool(ff.get('external'))}",
            f"RiverFlash : binaire présent={bool(rf.get('riverflash_bin_present'))} · "
            f"workflow par défaut={rf.get('workflow_id') or '—'} · arrêt après rendu={bool(rf.get('stop_after_render'))}",
        ]
        active = rf.get("active")
        if isinstance(active, dict):
            rf_lines.append(
                f"Rendu actif : {active.get('job_id') or active.get('id')} · statut={active.get('status')} · "
                f"phase={active.get('phase')}"
            )
        else:
            rf_lines.append("Rendu actif : aucun.")
        self._set_status(self.gw_rf_label, "\n".join(rf_lines), None)

        self.gw_start_btn.set_sensitive(not running and not self._busy)
        self.gw_start_btn.set_tooltip_text(
            "Démarrer le daemon unifié (gateway 8740, proxy NPU 8742, MCP 8743)"
            if not running
            else "Daemon déjà actif"
        )
        self.gw_stop_btn.set_sensitive(running and not self._busy)
        self.gw_stop_btn.set_tooltip_text(
            "Arrêter le daemon possédé par le launcher"
            if running
            else "Daemon inactif"
        )

    # ------------------------------------------------------------------
    # Données initiales et listes
    # ------------------------------------------------------------------

    def _load_initial_data(self) -> None:
        try:
            self.local_images = core.local_halogen_images()
        except Exception:
            self.local_images = []
        self.hal_rows = core.list_halogen(self.cfg, catalog=self.catalog, local_images=self.local_images)
        self.dr_rows = core.list_deepriver(self.cfg)
        self.gufo_rows = gufo_mod.list_variants(self.cfg)
        self.omni_rows = [row for row in self.gufo_rows if row.get("modality") == "omni"]
        self._hal_rows_by_key = {row["key"]: row for row in self.hal_rows}
        self._dr_rows_by_id = {row["id"]: row for row in self.dr_rows}
        self._gufo_rows_by_key = {row["key"]: row for row in self.gufo_rows}
        self.gufo_status = gufo_mod.status(self.cfg, query_health=False)
        self.omni_status = gufo_mod.omni_status(self.cfg, query_health=False)
        self._loading = True
        self._populate_halogen_list()
        self._populate_deepriver_list()
        self._populate_gufo_list()
        self._load_halogen_widgets_from_cfg()

        preferred = "qwen4-35b-a3b-ht4-abliterated-fp8g"
        if preferred not in self._hal_rows_by_key:
            ready = [row["key"] for row in self.hal_rows if row["available"]]
            preferred = ready[0] if ready else (self.hal_rows[0]["key"] if self.hal_rows else "")
        self.selected_hal_key = preferred or None
        for row, key in self._hal_row_keys.items():
            if key == self.selected_hal_key:
                self.hal_listbox.select_row(row)
                break

        preferred_dr = "flash"
        if preferred_dr not in self._dr_rows_by_id:
            ready_dr = [row["id"] for row in self.dr_rows if row["available"]]
            preferred_dr = ready_dr[0] if ready_dr else (self.dr_rows[0]["id"] if self.dr_rows else "")
        self.selected_dr_id = preferred_dr or None
        for row, pid in self._dr_row_ids.items():
            if pid == self.selected_dr_id:
                self.dr_listbox.select_row(row)
                break

        preferred_gufo = "deepseek41"
        if preferred_gufo not in self._gufo_rows_by_key:
            ready_gufo = [row["key"] for row in self.gufo_rows if row["available"]]
            preferred_gufo = ready_gufo[0] if ready_gufo else (self.gufo_rows[0]["key"] if self.gufo_rows else "")
        self.selected_gufo_key = preferred_gufo or None
        for row, key in self._gufo_row_keys.items():
            if key == self.selected_gufo_key:
                self.gufo_listbox.select_row(row)
                break

        self._loading = False
        self._update_halogen_detail()
        self._update_deepriver_detail()
        self._update_gufo_detail()
        self._refresh_npu_models_sync()

    def _populate_halogen_list(self) -> None:
        child = self.hal_listbox.get_first_child()
        while child is not None:
            nxt = child.get_next_sibling()
            self.hal_listbox.remove(child)
            child = nxt
        self._hal_row_keys = {}
        for data in self.hal_rows:
            key = data["key"]
            ws = data.get("weight_status") or {}
            row = Gtk.ListBoxRow()
            box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
            box.set_margin_top(7)
            box.set_margin_bottom(7)
            box.set_margin_start(8)
            box.set_margin_end(8)
            title = Gtk.Label(label=data.get("label") or key, xalign=0)
            title.set_wrap(True)
            title.set_max_width_chars(38)
            title.add_css_class("heading")
            if data["available"]:
                sub_text = f"PRÊT · {key} · {float(data.get('weights_gib') or 0):.1f} GiB"
            elif data.get("launchable") is False:
                sub_text = f"NON LANÇABLE · {key} · programme manquant"
                if ws.get("missing"):
                    sub_text += f" · {len(ws['missing'])} poids non téléchargés"
            else:
                reasons: list[str] = []
                if ws.get("missing"):
                    reasons.append(f"{len(ws['missing'])} fichier(s) manquant(s)")
                if ws.get("problems"):
                    reasons.append("fichiers en conflit")
                if not data.get("image"):
                    reasons.append(data.get("image_error") or "image locale absente")
                sub_text = f"INCOMPLET · {key}" + (" · " + " ; ".join(reasons) if reasons else "")
                if data.get("downloadable") is False:
                    sub_text += " · téléchargement indisponible"
            if data.get("experimental"):
                sub_text += " · expérimental"
            if data.get("legacy"):
                sub_text += " · legacy"
            if data.get("draft_label"):
                sub_text += f" · brouillon : {data['draft_label']}"
            sub = Gtk.Label(label=sub_text, xalign=0)
            sub.set_wrap(True)
            sub.set_max_width_chars(42)
            sub.add_css_class("caption")
            if data["available"]:
                sub.add_css_class("dim-label")
            else:
                sub.add_css_class("warning")
            box.append(title)
            box.append(sub)
            row.set_child(box)
            self.hal_listbox.append(row)
            self._hal_row_keys[row] = key

    def _populate_deepriver_list(self) -> None:
        child = self.dr_listbox.get_first_child()
        while child is not None:
            nxt = child.get_next_sibling()
            self.dr_listbox.remove(child)
            child = nxt
        self._dr_row_ids = {}
        for data in self.dr_rows:
            pid = data["id"]
            row = Gtk.ListBoxRow()
            box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
            box.set_margin_top(7)
            box.set_margin_bottom(7)
            box.set_margin_start(8)
            box.set_margin_end(8)
            title = Gtk.Label(label=data.get("label") or pid, xalign=0)
            title.set_wrap(True)
            title.set_max_width_chars(38)
            title.add_css_class("heading")
            if data["available"]:
                sub_text = f"PRÊT · {pid} · {int(data.get('context_window') or 0):,} tokens"
            else:
                reasons = " ; ".join(data.get("reasons") or []) or "prérequis manquants"
                sub_text = f"INDISPONIBLE · {pid} · {reasons}"
            if data.get("experimental"):
                sub_text += " · expérimental"
            if data.get("legacy"):
                sub_text += " · legacy"
            sub = Gtk.Label(label=sub_text, xalign=0)
            sub.set_wrap(True)
            sub.set_max_width_chars(42)
            sub.add_css_class("caption")
            if data["available"]:
                sub.add_css_class("dim-label")
            else:
                sub.add_css_class("warning")
            box.append(title)
            box.append(sub)
            row.set_child(box)
            self.dr_listbox.append(row)
            self._dr_row_ids[row] = pid

    def _populate_gufo_list(self) -> None:
        selected_key = self.selected_gufo_key
        child = self.gufo_listbox.get_first_child()
        while child is not None:
            nxt = child.get_next_sibling()
            self.gufo_listbox.remove(child)
            child = nxt
        self._gufo_row_keys = {}
        for data in self.gufo_rows:
            key = data["key"]
            ws = data.get("weight_status") or {}
            row = Gtk.ListBoxRow()
            box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
            box.set_margin_top(7)
            box.set_margin_bottom(7)
            box.set_margin_start(8)
            box.set_margin_end(8)
            title = Gtk.Label(label=data.get("label") or key, xalign=0)
            title.set_wrap(True)
            title.set_max_width_chars(38)
            title.add_css_class("heading")
            if data["available"]:
                sub_text = f"PRÊT · {key} · {float(data.get('weights_gib') or 0):.1f} GiB"
            elif not data.get("launchable"):
                sub_text = f"NON LANÇABLE · {key} · {data.get('unavailable_reason') or ''}"
            else:
                reasons: list[str] = []
                if ws.get("missing"):
                    reasons.append(f"{len(ws['missing'])} fichier(s) manquant(s)")
                if not data.get("image"):
                    reasons.append(data.get("image_error") or "image locale absente")
                sub_text = f"INCOMPLET · {key}" + (" · " + " ; ".join(reasons) if reasons else "")
            sub = Gtk.Label(label=sub_text, xalign=0)
            sub.set_wrap(True)
            sub.set_max_width_chars(42)
            sub.add_css_class("caption")
            if data["available"]:
                sub.add_css_class("dim-label")
            else:
                sub.add_css_class("warning")
            box.append(title)
            box.append(sub)
            row.set_child(box)
            self.gufo_listbox.append(row)
            self._gufo_row_keys[row] = key
        if selected_key:
            for row, key in self._gufo_row_keys.items():
                if key == selected_key:
                    self.gufo_listbox.select_row(row)
                    break

    def _gufo_filter(self, row: Gtk.ListBoxRow) -> bool:
        query = str(getattr(self, "_gufo_query", "") or "").strip().lower()
        if not query:
            return True
        key = self._gufo_row_keys.get(row, "")
        data = self._gufo_rows_by_key.get(key) or {}
        haystack = " ".join(
            str(data.get(field) or "")
            for field in ("key", "label", "modality", "provider", "license", "note")
        ).lower()
        return query in haystack

    def _on_gufo_search_changed(self, entry: Gtk.SearchEntry) -> None:
        self._gufo_query = entry.get_text()
        self.gufo_listbox.invalidate_filter()

    def _on_gufo_row_selected(self, _listbox: Gtk.ListBox, row: Gtk.ListBoxRow | None) -> None:
        if row is None:
            return
        self.selected_gufo_key = self._gufo_row_keys.get(row)
        self._update_gufo_detail()

    def _on_gufo_context_changed(self, row: Adw.EntryRow, _pspec: Any) -> None:
        text = row.get_text().strip()
        if not text:
            self.gufo_overrides.pop("context", None)
            return
        try:
            self.gufo_overrides["context"] = int(text)
        except ValueError:
            self.gufo_overrides.pop("context", None)

    def _update_gufo_detail(self) -> None:
        key = self.selected_gufo_key
        data = self._gufo_rows_by_key.get(key) if key else None
        if not data:
            self.gufo_title.set_text("Sélectionnez un preset Gufo")
            self.gufo_badges.set_text("")
            self.gufo_state_label.set_text("")
            self.gufo_summary.set_text("")
            self.gufo_cmd_buffer.set_text("")
            self.gufo_download_label.set_text("")
            self.gufo_update_label.set_text("")
            return
        self.gufo_title.set_text(data.get("label") or key)
        ws = data.get("weight_status") or {}
        badges = [
            str(data.get("modality") or "llm"),
            f"{float(data.get('weights_gib') or 0):.1f} GiB",
            f"ctx {int(data.get('context') or 0):,}",
            str(data.get("license") or ""),
        ]
        self.gufo_badges.set_text(" · ".join(badges))
        state = "PRÊT" if data.get("available") else "INCOMPLET"
        if not data.get("launchable"):
            state = "NON LANÇABLE"
        self.gufo_state_label.set_text(
            f"{state} · {len(ws.get('missing') or [])} fichier(s) manquant(s) · "
            f"image {data.get('image') or 'absente'}"
        )
        self.gufo_summary.set_text(data.get("note") or "")
        current_context = str(self.gufo_overrides.get("context") or "")
        if self.gufo_context_row.get_text().strip() != current_context:
            self.gufo_context_row.set_text(current_context)
        try:
            spec = gufo_mod.launch_spec(key, self.cfg, overrides=self.gufo_overrides)
            self.gufo_spec = spec
            self.gufo_cmd_buffer.set_text(" ".join(spec.get("args") or []))
            self.gufo_download_label.set_text(
                f"{len(ws.get('missing') or [])} fichier(s) manquant(s) · "
                f"{core.format_bytes(sum(int(f.get('size') or 0) for f in (data.get('bundleFiles') or [])))} au total"
            )
        except Exception as exc:
            self.gufo_spec = None
            self.gufo_cmd_buffer.set_text(f"(commande indisponible : {exc})")
        self.gufo_start_btn.set_sensitive(bool(self.gufo_spec and not self.gufo_spec.get("image_error")))
        self.gufo_stop_btn.set_sensitive(bool(self.gufo_status.get("owned")))
        self.gufo_download_btn.set_sensitive(bool(data.get("downloadable")))
        self.gufo_update_label.set_text(
            f"Image courante : {gufo_mod.current_version(self.cfg)} · "
            f"conteneur : {'actif' if self.gufo_status.get('owned') else 'inactif'}"
        )

    def _refresh_gufo_logs(self) -> None:
        try:
            self.gufo_logs_buffer.set_text(gufo_mod.logs(self.cfg, lines=200))
        except Exception as exc:
            self.gufo_logs_buffer.set_text(f"(journaux Gufo indisponibles : {exc})")

    def _on_gufo_logs_expanded(self, expander: Gtk.Expander, _pspec: Any) -> None:
        if expander.get_expanded():
            self._refresh_gufo_logs()

    def _load_halogen_widgets_from_cfg(self) -> None:
        opts = self.cfg.get("halogen") or {}
        profile = str(opts.get("context_profile") or "1m")
        idx = self._context_keys.index(profile) if profile in self._context_keys else 0
        self.hal_context_combo.set_selected(idx)
        self.hal_slots_row.set_value(float(opts.get("kv_slots") or 1))
        pool = opts.get("kv_pool_positions")
        self.hal_pool_row.set_text("" if pool in (None, "", 0, "0") else str(pool))
        self.hal_kv8_row.set_active(bool(opts.get("kv8")))
        vision = opts.get("vision")
        self.hal_vision_combo.set_selected(0 if vision is None else 1 if vision else 2)
        prefill = opts.get("prefill_max_tok")
        self.hal_prefill_row.set_text("" if prefill in (None, "") else str(prefill))
        self.hal_cache_row.set_text(str(opts.get("prompt_cache_dir") or ""))

    # ------------------------------------------------------------------
    # Sélection et filtres
    # ------------------------------------------------------------------

    def _hal_filter(self, row: Gtk.ListBoxRow) -> bool:
        query = self._hal_query
        if not query:
            return True
        key = self._hal_row_keys.get(row, "")
        data = self._hal_rows_by_key.get(key, {})
        haystack = " ".join(
            str(item)
            for item in (
                key,
                data.get("label") or "",
                data.get("dsh_id") or "",
                data.get("geometry") or "",
                "loom" if data.get("group") == "Loom" else "",
            )
        ).lower()
        return query in haystack

    def _on_hal_search_changed(self, entry: Gtk.SearchEntry) -> None:
        self._hal_query = entry.get_text().strip().lower()
        self.hal_listbox.invalidate_filter()

    def _on_hal_row_selected(self, _listbox: Gtk.ListBox, row: Gtk.ListBoxRow | None) -> None:
        if row is None:
            return
        key = self._hal_row_keys.get(row)
        if not key:
            return
        self.selected_hal_key = key
        if self._loading:
            return
        self._hal_input_error = None
        self._update_halogen_detail()

    def _on_dr_row_selected(self, _listbox: Gtk.ListBox, row: Gtk.ListBoxRow | None) -> None:
        if row is None:
            return
        pid = self._dr_row_ids.get(row)
        if not pid:
            return
        self.selected_dr_id = pid
        if self._loading:
            return
        self._update_deepriver_detail()

    # ------------------------------------------------------------------
    # Options Halogen
    # ------------------------------------------------------------------

    def _on_hal_option_changed(self, *_args: Any) -> None:
        if self._loading:
            return
        if self._option_timeout_id:
            GLib.source_remove(self._option_timeout_id)
        self._option_timeout_id = GLib.timeout_add(300, self._apply_hal_option_change)

    def _apply_hal_option_change(self) -> bool:
        self._option_timeout_id = 0
        self._sync_halogen_options_from_widgets()
        return False

    def _flush_pending_option_change(self) -> None:
        if self._option_timeout_id:
            GLib.source_remove(self._option_timeout_id)
            self._option_timeout_id = 0
        self._sync_halogen_options_from_widgets()

    def _set_entry_error(self, row: Adw.EntryRow, message: str | None) -> None:
        if message:
            row.add_css_class("error")
            row.set_tooltip_text(message)
        else:
            row.remove_css_class("error")
            row.set_tooltip_text(None)

    def _sync_halogen_options_from_widgets(self) -> None:
        opts = self.cfg.setdefault("halogen", {})
        errors: list[str] = []
        idx = int(self.hal_context_combo.get_selected())
        if 0 <= idx < len(self._context_keys):
            opts["context_profile"] = self._context_keys[idx]
        else:
            errors.append("profil de contexte non sélectionné")
        try:
            slots = int(round(float(self.hal_slots_row.get_value())))
        except Exception:
            slots = 0
        if 1 <= slots <= 16:
            opts["kv_slots"] = slots
        else:
            errors.append("slots KV invalides (1 à 16)")
        self._set_entry_error(self.hal_slots_row, None if 1 <= slots <= 16 else "1 à 16")

        pool_text = self.hal_pool_row.get_text().strip()
        if not pool_text or pool_text.lower() == "auto":
            opts["kv_pool_positions"] = None
            self._set_entry_error(self.hal_pool_row, None)
        else:
            try:
                pool_val = int(pool_text, 10)
                if not (512 <= pool_val <= 16 * 1024 * 1024):
                    raise ValueError
                opts["kv_pool_positions"] = pool_val
                self._set_entry_error(self.hal_pool_row, None)
            except ValueError:
                errors.append("pool KV invalide : entier entre 512 et 16777216, ou vide/auto")
                self._set_entry_error(self.hal_pool_row, "Entier entre 512 et 16777216, ou vide/auto")

        opts["kv8"] = bool(self.hal_kv8_row.get_active())
        vidx = int(self.hal_vision_combo.get_selected())
        if vidx == 0:
            opts["vision"] = None
        elif vidx == 1:
            opts["vision"] = True
        elif vidx == 2:
            opts["vision"] = False
        else:
            opts["vision"] = None

        prefill_text = self.hal_prefill_row.get_text().strip()
        if not prefill_text or prefill_text.lower() == "auto":
            opts["prefill_max_tok"] = None
            self._set_entry_error(self.hal_prefill_row, None)
        else:
            try:
                prefill_val = int(prefill_text, 10)
                if prefill_val < 1024:
                    raise ValueError
                opts["prefill_max_tok"] = prefill_val
                self._set_entry_error(self.hal_prefill_row, None)
            except ValueError:
                errors.append("prefill max invalide : entier >= 1024, ou vide/auto")
                self._set_entry_error(self.hal_prefill_row, "Entier >= 1024, ou vide/auto")

        opts["prompt_cache_dir"] = self.hal_cache_row.get_text().strip()
        self._hal_input_error = " ; ".join(errors) if errors else None
        if not errors:
            try:
                core.save_config(self.cfg)
            except Exception as exc:
                self._hal_input_error = f"échec d'enregistrement de la configuration : {exc}"
        self._update_halogen_detail()

    def _apply_hal_option_sensitivity(self, data: dict[str, Any]) -> None:
        geometry = data.get("geometry")
        is_loom = geometry == "loom" or data.get("group") == "Loom"
        is_inkling = geometry == "inkling"
        is_dense27 = geometry == "dense27"
        editable = not self._busy
        self.hal_options_group.set_sensitive(editable)
        self.hal_context_combo.set_sensitive(editable and not is_loom)
        self.hal_slots_row.set_sensitive(editable and not (is_loom or is_inkling))
        self.hal_pool_row.set_sensitive(editable and not (is_loom or is_inkling))
        # KV8 reste modifiable pour tous les presets : Loom/Qwen3.8-27B le refusent
        # explicitement dans le cœur, et Inkling l'ignore ; l'utilisateur doit
        # pouvoir le désactiver sans changer de variante.
        self.hal_kv8_row.set_sensitive(editable)
        self.hal_prefill_row.set_sensitive(editable and not (is_loom or is_inkling))
        self.hal_cache_row.set_sensitive(editable and not is_inkling)

    # ------------------------------------------------------------------
    # Détails Halogen / DeepRiver
    # ------------------------------------------------------------------

    def _update_halogen_detail(self) -> None:
        key = self.selected_hal_key
        data = self._hal_rows_by_key.get(key) if key else None
        if not data:
            self._hal_spec = None
            self.hal_title.set_text("Sélectionnez une variante Halogen")
            self.hal_badges.set_text("")
            self.hal_state_label.set_text("")
            self.hal_summary.set_text("")
            self.hal_blockers.set_text("")
            self.hal_estimate.set_text("")
            self.hal_cmd_buffer.set_text("")
            self.hal_start_btn.set_sensitive(False)
            self.hal_stop_btn.set_sensitive(False)
            self.hal_download_btn.set_sensitive(False)
            if not self._hal_downloading:
                self.hal_cancel_download_btn.set_sensitive(False)
                self._set_status(
                    self.hal_download_label,
                    "Aucun téléchargement en cours ; sélectionnez une variante pour voir les fichiers manquants.",
                    None,
                )
            return

        self.hal_title.set_text(str(data.get("label") or key))
        ws = data.get("weight_status") or {}
        launchable = bool(data.get("launchable", True))
        if launchable:
            parts = ["PRÊT" if data.get("available") else "INCOMPLET"]
        else:
            parts = ["NON LANÇABLE"]
        if not launchable and data.get("unavailable_reason"):
            parts.append(str(data["unavailable_reason"]))
        if ws.get("missing"):
            parts.append(f"{len(ws['missing'])} fichier(s) manquant(s)")
        if ws.get("problems"):
            parts.append("fichiers en conflit")
        if data.get("image"):
            parts.append(f"image {data['image']}")
        else:
            parts.append(data.get("image_error") or "image locale absente")
        if data.get("experimental"):
            parts.append("expérimental")
        if data.get("legacy"):
            parts.append("legacy")
        if data.get("draft_label"):
            parts.append(f"brouillon : {data['draft_label']}")
        parts.append(f"clé : {key}")
        self.hal_badges.set_text(" · ".join(parts))

        self._apply_hal_option_sensitivity(data)

        spec: dict[str, Any] | None = None
        plan_error: str | None = None
        try:
            spec = core.halogen_launch_spec(
                key, self.cfg, catalog=self.catalog, local_images=self.local_images
            )
        except core.LauncherError as exc:
            plan_error = str(exc)
        self._hal_spec = spec

        hal = self.hal_status or {}
        if hal.get("owned"):
            container = hal.get("container") or {}
            health = hal.get("health") or {}
            state_text = (
                f"État launcher : {'actif' if hal.get('running') else 'conteneur arrêté'} — "
                f"{hal.get('container_name')} (variante {hal.get('variant')}), "
                f"santé {'prête' if hal.get('ready') else 'non prête'}"
            )
            if health:
                state_text += (
                    f" · modèle {health.get('model')} · en cours {health.get('in_flight')}"
                    f" · file {health.get('queued')}"
                )
            if container:
                state_text += f" · conteneur {str(container.get('id') or '')[:12]}"
        elif hal.get("foreign_container"):
            state_text = (
                f"Attention : le nom {hal.get('container_name')} est occupé par un conteneur "
                "non possédé par le launcher ; aucune action ne sera entreprise dessus."
            )
        else:
            state_text = "État launcher : inactif (aucun conteneur Halogen possédé)."
        self._set_status(
            self.hal_state_label,
            state_text,
            "warning" if hal.get("foreign_container") else None,
        )

        api_port = int(spec["api_port"]) if spec else int((self.cfg.get("halogen") or {}).get("api_port") or 8741)
        summary_lines = [
            f"Modèle DSH : {data.get('dsh_id')} → http://127.0.0.1:{api_port}/v1",
        ]
        if spec:
            summary_lines.append(
                f"Contexte : {spec['context']:,} ({spec['context_profile']}) · "
                f"slots KV : {spec['slots']} · pool KV : {spec['pool']:,} · "
                f"KV8 : {'oui' if spec['kv8'] else 'non'} · vision : {'oui' if spec['vision'] else 'non'}"
            )
            if spec.get("prefill_capacity") is not None:
                summary_lines.append(
                    f"Prefill Loom : capacité {spec['prefill_max_tok']:,} · "
                    f"sortie max : {spec['max_tok']:,} · "
                    f"verrouillage poids : {'oui' if spec['weights_lock'] else 'non'} · "
                    f"géométrie : {data.get('geometry') or 'standard'}"
                )
            else:
                summary_lines.append(
                    f"Prefill max : {spec['prefill_max_tok']:,} · "
                    f"verrouillage poids : {'oui' if spec['weights_lock'] else 'non'} · "
                    f"géométrie : {data.get('geometry') or 'standard'}"
                )
            loom_package = spec.get("loom_package")
            if loom_package:
                override_note = (
                    "override dérivé : "
                    + core.loom_override_state_label(
                        ((spec.get("status") or {}).get("preset_override") or {}).get("state")
                    )
                    if loom_package.get("override")
                    else "paquet source"
                )
                summary_lines.append(
                    f"Paquet Loom : {loom_package.get('checkpoint')} "
                    f"(preset {loom_package.get('preset')}, {override_note})"
                )
            summary_lines.append(
                f"Image : {spec['image'] or '(aucune image locale)'} (locale, --pull=never)"
            )
        self.hal_summary.set_text("\n".join(summary_lines))

        blockers: list[str] = []
        if self._hal_input_error:
            blockers.append(f"Option invalide : {self._hal_input_error}")
        if plan_error:
            blockers.append(plan_error)
        if spec:
            status = spec.get("status") or {}
            if not status.get("ready"):
                missing = status.get("missing") or []
                problems = status.get("problems") or []
                detail = f"{len(missing)} fichier(s) manquant(s)"
                if missing:
                    detail += " : " + ", ".join(missing[:4]) + ("…" if len(missing) > 4 else "")
                if problems:
                    detail += " ; " + " ; ".join(problems[:2])
                blockers.append("Variante incomplète — " + detail)
            if not spec.get("image"):
                blockers.append(spec.get("image_error") or "image Halogen locale absente")
            blockers.extend(
                core.guard_blockers(
                    self.cfg,
                    engine="halogen",
                    estimate=spec.get("estimate"),
                    catalog=self.catalog,
                    hal_status=hal,
                )
            )
        else:
            if not plan_error:
                blockers.append("Plan de lancement indisponible.")
            blockers.extend(
                core.guard_blockers(self.cfg, engine="halogen", catalog=self.catalog, hal_status=hal)
            )
        if not self._initial_refresh_done:
            blockers.append("Vérification de l'état des moteurs en cours…")
        # Dédoublonnage en préservant l'ordre.
        seen: set[str] = set()
        blockers = [b for b in blockers if not (b in seen or seen.add(b))]
        if blockers:
            self._set_status(
                self.hal_blockers,
                "Blocages :\n" + "\n".join(f"  • {item}" for item in blockers),
                "error",
            )
        else:
            self._set_status(self.hal_blockers, "Aucun blocage : démarrage possible.", "success")

        if spec:
            est = spec["estimate"]
            self.hal_estimate.set_text(
                f"Estimation mémoire : total {est['total_gib']:.1f} GiB = poids {est['weights_gib']:.1f} "
                f"+ KV {est['kv_gib']:.1f} + travail {est['working_gib']:.1f} + vision {est['vision_gib']:.1f} "
                f"· GPU/GTT {est['gpu_gib']:.1f} GiB\n"
                "Estimation indicative (budgets paquet/Workspace) ; aucune performance mesurée."
            )
        elif plan_error:
            self.hal_estimate.set_text(f"Estimation indisponible : {plan_error}")
        else:
            self.hal_estimate.set_text("")

        if spec and spec.get("args"):
            self.hal_cmd_buffer.set_text("podman " + shlex.join(spec["args"]))
        elif spec and not spec.get("image"):
            self.hal_cmd_buffer.set_text("(commande indisponible : image Halogen locale absente)")
        else:
            self.hal_cmd_buffer.set_text("")

        locked = self._busy or self._hal_downloading
        can_start = bool(spec and not blockers and not locked)
        self.hal_start_btn.set_sensitive(can_start)
        self.hal_start_btn.set_tooltip_text(blockers[0] if blockers else "Démarrer le conteneur Halogen dédié")
        self.hal_stop_btn.set_sensitive(bool(hal.get("owned")) and not locked)
        self.hal_stop_btn.set_tooltip_text(
            "Arrêter et retirer le conteneur Halogen possédé par le launcher"
            if hal.get("owned")
            else "Aucun conteneur Halogen possédé à arrêter"
        )
        self._update_halogen_download_controls(data)

    def _update_halogen_download_controls(self, data: dict[str, Any]) -> None:
        key = str(data.get("key") or "")
        if self._hal_downloading:
            self.hal_download_btn.set_sensitive(False)
            self.hal_download_btn.set_tooltip_text("Téléchargement des poids Halogen en cours…")
            self.hal_cancel_download_btn.set_sensitive(True)
            return
        self.hal_cancel_download_btn.set_sensitive(False)
        if data.get("launchable") is False:
            reason = data.get("unavailable_reason") or "variante non lançable"
            self.hal_download_btn.set_sensitive(False)
            self.hal_download_btn.set_tooltip_text(reason)
            self._set_status(
                self.hal_download_label,
                f"Téléchargement indisponible : {reason}",
                "warning",
            )
            return
        if not data.get("downloadable"):
            reason = data.get("download_reason") or "plan de bundle indisponible"
            self.hal_download_btn.set_sensitive(False)
            self.hal_download_btn.set_tooltip_text(reason)
            self._set_status(
                self.hal_download_label,
                f"Téléchargement indisponible : {reason}",
                "warning",
            )
            return
        try:
            plan = core.halogen_download_plan(key, self.catalog)
        except core.LauncherError as exc:
            self.hal_download_btn.set_sensitive(False)
            self.hal_download_btn.set_tooltip_text(str(exc))
            self._set_status(
                self.hal_download_label,
                f"Plan de téléchargement indisponible : {exc}",
                "error",
            )
            return
        if plan.get("problems"):
            problem = str(plan["problems"][0])
            self.hal_download_btn.set_sensitive(False)
            self.hal_download_btn.set_tooltip_text(problem)
            self._set_status(
                self.hal_download_label,
                "Téléchargement bloqué (fichiers existants préservés) : "
                + " ; ".join(str(item) for item in plan["problems"][:2]),
                "error",
            )
            return
        if plan.get("complete"):
            self.hal_download_btn.set_sensitive(False)
            self.hal_download_btn.set_tooltip_text("Tous les fichiers sont déjà vérifiés sur disque")
            self._set_status(
                self.hal_download_label,
                f"Tous les fichiers sont déjà vérifiés ({plan['files_total']} fichier(s), "
                f"{core.format_bytes(plan['bytes_total'])}) dans {plan['model_dir']}.",
                "success",
            )
            return
        self.hal_download_btn.set_sensitive(not self._busy)
        self.hal_download_btn.set_tooltip_text(
            f"{plan['files_pending']} fichier(s) en attente "
            f"({core.format_bytes(plan['bytes_pending'])}) — téléchargement explicite avec confirmation"
        )
        self._set_status(
            self.hal_download_label,
            f"Fichiers en attente : {plan['files_pending']}/{plan['files_total']} "
            f"({core.format_bytes(plan['bytes_pending'])}) — reprise .partial et vérification "
            "SHA-256 ; aucun téléchargement automatique.",
            None,
        )

    def _update_deepriver_detail(self) -> None:
        pid = self.selected_dr_id
        data = self._dr_rows_by_id.get(pid) if pid else None
        if not data:
            self.dr_title.set_text("Sélectionnez un profil DeepRiver")
            self.dr_badges.set_text("")
            self.dr_state_label.set_text("")
            self.dr_summary.set_text("")
            self.dr_blockers.set_text("")
            self.dr_cmd_buffer.set_text("")
            self.dr_start_btn.set_sensitive(False)
            self.dr_stop_btn.set_sensitive(False)
            return

        self.dr_title.set_text(str(data.get("label") or pid))
        badge_parts = ["PRÊT" if data.get("available") else "INDISPONIBLE", f"profil : {pid}"]
        if data.get("experimental"):
            badge_parts.append("expérimental")
        if data.get("legacy"):
            badge_parts.append("legacy")
        self.dr_badges.set_text(" · ".join(badge_parts))

        dr = self.dr_status or {}
        if dr.get("owned"):
            health = dr.get("health") or {}
            state_text = (
                f"État launcher : actif — pid {dr.get('pid')}, profil {dr.get('profile')}, "
                f"modèle {dr.get('model_id')!r}, santé {'prête' if dr.get('ready') else 'non prête'}"
            )
            if health:
                state_text += f" · health keys {', '.join(sorted(health)[:6])}"
        elif dr.get("identity_conflict"):
            state_text = (
                "Attention : le PID enregistré existe mais son identité ne correspond plus ; "
                "inspection manuelle requise, aucun signal ne sera envoyé."
            )
        elif dr.get("untracked_pid"):
            state_text = (
                f"Attention : processus DeepRiver non possédé dans le RUN_DIR "
                f"(pid {dr['untracked_pid']['pid']}) ; jamais adopté ni arrêté."
            )
        elif dr.get("stale_record"):
            state_text = "État enregistré obsolète (processus absent) ; nettoyé au prochain arrêt/démarrage."
        else:
            state_text = "État launcher : inactif (aucune instance DeepRiver possédée)."
        self._set_status(
            self.dr_state_label,
            state_text,
            "warning" if (dr.get("identity_conflict") or dr.get("untracked_pid") or dr.get("stale_record")) else None,
        )

        paths = core.deepriver_paths(self.cfg)
        summary_lines = [
            f"Nom servi / modèle DSH (id exact) : {data.get('dsh_id')}",
            f"Alias : {data.get('alias') or '—'}",
            f"Contexte : {int(data.get('context_window') or 0):,} tokens · groupe : {data.get('group') or '—'}",
            f"RUN_DIR : {paths['run_dir']}",
            f"LOG_DIR : {paths['log_dir']}",
            f"CACHE_DISK : {paths['cache_dir']}",
            f"Configuration : {paths['config_file']}",
        ]
        if data.get("summary"):
            summary_lines.append(str(data["summary"]))
        if data.get("reasons"):
            summary_lines.append("Raisons d'indisponibilité : " + " ; ".join(data["reasons"]))
        self.dr_summary.set_text("\n".join(summary_lines))

        blockers: list[str] = []
        if not data.get("available"):
            blockers.append(
                "Profil indisponible : "
                + (" ; ".join(data.get("reasons") or []) or "prérequis manquants")
            )
        blockers.extend(core.guard_blockers(self.cfg, engine="deepriver", hal_status=self.hal_status or {}))
        if not self._initial_refresh_done:
            blockers.append("Vérification de l'état des moteurs en cours…")
        seen: set[str] = set()
        blockers = [b for b in blockers if not (b in seen or seen.add(b))]
        if blockers:
            self._set_status(
                self.dr_blockers,
                "Blocages :\n" + "\n".join(f"  • {item}" for item in blockers),
                "error",
            )
        else:
            self._set_status(self.dr_blockers, "Aucun blocage : démarrage possible.", "success")

        config_file = paths["config_file"]
        self.dr_cmd_buffer.set_text(
            shlex.join(
                [
                    str(paths["server_dir"] / "start.sh"),
                    "--config",
                    str(config_file),
                    "--profile",
                    str(pid),
                    "--yes",
                    "--wait",
                ]
            )
        )

        self.dr_start_btn.set_sensitive(bool(not blockers and not self._busy))
        self.dr_start_btn.set_tooltip_text(blockers[0] if blockers else "Démarrer le profil DeepRiver dans le port dédié")
        can_stop = bool(dr.get("record")) and not dr.get("identity_conflict") and not self._busy
        self.dr_stop_btn.set_sensitive(can_stop)
        self.dr_stop_btn.set_tooltip_text(
            "Arrêter l'instance DeepRiver possédée par le launcher"
            if can_stop
            else "Aucune instance DeepRiver possédée arrêtable (identité vérifiée)"
        )

    # ------------------------------------------------------------------
    # Opérations Riverfield
    # ------------------------------------------------------------------

    def _rf_configure(self, patch: dict[str, Any]) -> dict[str, Any]:
        """Applique un patch Riverfield via le daemon si actif, sinon en local (config persistée)."""
        if self._gateway_daemon_active():
            return self._gui_gateway_mcp_call("riverfield_configure", patch, timeout=30.0)
        import brlauncher_riverflash as rf_mod

        updated = rf_mod.update_riverfield_config(copy.deepcopy(self.cfg), patch, save=True)
        rfc = updated.get("riverflash") or {}
        return {
            "ok": True,
            "keep_warm": bool(rfc.get("keep_warm", False)),
            "keep_warm_ttl_s": rfc.get("keep_warm_ttl_s", 600),
            "stop_after_render": bool(rfc.get("stop_after_render", True)),
            "workflow_id": rfc.get("workflow_id", ""),
        }

    def _on_rf_start_clicked(self, *_args: Any) -> None:
        if self._busy:
            return
        rf = self.riverflash_status or {}
        ff = rf.get("freefield") or {}
        if ff.get("running"):
            return
        if not self._gateway_daemon_active():
            self._toast("Démarrez d'abord le daemon gateway")
            return
        body = (
            "La stack Riverfield possédée sera démarrée via `start.sh --on-demand` sous bail GPU exclusif "
            "(Halogen/DeepRiver seront parqués si nécessaire par le gateway).\n"
            "Une instance Freefield/ComfyUI externe n'est jamais arrêtée. Les modèles/apps déclarés par Freefield "
            "restent locaux : aucun téléchargement de poids n'est effectué par le launcher."
        )
        self._confirm(
            "Démarrer la stack Riverfield ?",
            body,
            "Démarrer",
            self._do_rf_start,
        )

    def _do_rf_start(self) -> None:
        self._set_busy(True)
        self._set_status(self.rf_op_label, "Démarrage de la stack Riverfield possédée (bail GPU, Freefield, ComfyUI)…", None)

        def work() -> Any:
            return self._gui_gateway_mcp_call("riverfield_start", {"reason": "gui"}, timeout=300.0)

        def done(result: Any) -> None:
            result = result if isinstance(result, dict) else {}
            if result.get("already_running"):
                if result.get("owned"):
                    message = "Stack Riverfield déjà lancée et possédée par le launcher (bail GPU conservé)."
                else:
                    message = "Une instance Riverfield externe est déjà en écoute ; elle n'est ni adoptée ni arrêtée par le launcher."
            elif result.get("started"):
                message = "Stack Riverfield possédée démarrée (bail GPU Riverfield actif)."
            else:
                message = "Riverfield : aucun démarrage nécessaire."
            if result.get("keep_warm_until"):
                message += f" Keep-warm jusqu'à {result.get('keep_warm_until')}."
            self._set_status(self.rf_op_label, message, "success")
            self._toast("Riverfield démarré" if result.get("started") else "Riverfield déjà prêt")

        self._run_worker(work, done, self.rf_op_label)

    def _on_rf_stop_clicked(self, *_args: Any) -> None:
        if self._busy:
            return
        rf = self.riverflash_status or {}
        ff = rf.get("freefield") or {}
        if not ff.get("owned"):
            return
        body = (
            "La stack Riverfield possédée par le launcher sera arrêtée et son bail GPU libéré. "
            "Une instance externe ou un ComfyUI non possédé n'est jamais arrêté."
        )
        self._confirm(
            "Arrêter la stack Riverfield possédée ?",
            body,
            "Arrêter",
            self._do_rf_stop,
            destructive=True,
        )

    def _do_rf_stop(self) -> None:
        self._set_busy(True)
        self._set_status(self.rf_op_label, "Arrêt de la stack Riverfield possédée…", None)

        def work() -> Any:
            if self._gateway_daemon_active():
                return self._gui_gateway_mcp_call("riverfield_stop", {}, timeout=180.0)
            import brlauncher_riverflash as rf_mod

            return rf_mod.RiverFlashManager(copy.deepcopy(self.cfg), None).stop(reason="gui")

        def done(result: Any) -> None:
            result = result if isinstance(result, dict) else {}
            if result.get("stopped"):
                message = "Stack Riverfield possédée arrêtée ; bail GPU libéré si détenu par Riverfield."
            else:
                message = "Riverfield : " + str(result.get("reason") or "aucune instance possédée à arrêter") + "."
            self._set_status(self.rf_op_label, message, "success")
            self._toast("Riverfield arrêté" if result.get("stopped") else "Aucune instance possédée")

        self._run_worker(work, done, self.rf_op_label)

    def _on_rf_open_clicked(self, _button: Any, target: str = "studio") -> None:
        rf = self.riverflash_status or {}
        urls = rf.get("urls") or {}
        url = urls.get(target)
        if not url:
            self._toast("URL Riverfield indisponible")
            return
        try:
            launcher = Gtk.UriLauncher.new(str(url))
            launcher.launch(self.window, None, self._on_rf_uri_launched)
        except Exception:
            import webbrowser

            try:
                if webbrowser.open(str(url), new=2):
                    self._toast(f"Ouvert : {url}")
                else:
                    self._toast(f"URL : {url}")
            except Exception as exc:
                self._toast(f"Ouverture impossible : {exc}")

    def _on_rf_uri_launched(self, launcher: Any, result: Any) -> None:
        try:
            launcher.launch_finish(result)
        except Exception as exc:
            self._toast(f"Ouverture impossible : {exc}")

    def _on_rf_keep_warm_toggled(self, *_args: Any) -> None:
        if self._rf_ui_syncing or self._busy:
            return
        enabled = bool(self.rf_keep_warm_row.get_active())
        self._set_busy(True)
        self._set_status(
            self.rf_op_label,
            "Activation du keep-warm Riverfield…" if enabled else "Désactivation du keep-warm Riverfield…",
            None,
        )

        def work() -> Any:
            return self._rf_configure({"keep_warm": enabled})

        def done(result: Any) -> None:
            self.cfg = core.load_config()
            result = result if isinstance(result, dict) else {}
            state = "activé" if result.get("keep_warm") else "désactivé"
            self._set_status(
                self.rf_op_label,
                f"Keep-warm Riverfield {state} (TTL {result.get('keep_warm_ttl_s')} s).",
                "success",
            )
            self._toast(f"Keep-warm Riverfield {state}")

        self._run_worker(work, done, self.rf_op_label)

    def _on_rf_keep_warm_ttl_changed(self, *_args: Any) -> None:
        if self._rf_ui_syncing or self._busy:
            return
        if self._rf_ttl_timeout_id:
            GLib.source_remove(self._rf_ttl_timeout_id)
        self._rf_ttl_timeout_id = GLib.timeout_add(600, self._apply_rf_keep_warm_ttl_change)

    def _apply_rf_keep_warm_ttl_change(self) -> bool:
        self._rf_ttl_timeout_id = 0
        if self._busy or not hasattr(self, "rf_keep_warm_ttl_row"):
            return False
        ttl = float(self.rf_keep_warm_ttl_row.get_value())
        self._set_busy(True)
        self._set_status(self.rf_op_label, f"Enregistrement du TTL keep-warm Riverfield ({ttl:.0f} s)…", None)

        def work() -> Any:
            return self._rf_configure({"keep_warm_ttl_s": ttl})

        def done(result: Any) -> None:
            self.cfg = core.load_config()
            result = result if isinstance(result, dict) else {}
            self._set_status(
                self.rf_op_label,
                f"TTL keep-warm Riverfield enregistré : {result.get('keep_warm_ttl_s')} s.",
                "success",
            )
            self._toast("TTL keep-warm Riverfield mis à jour")

        self._run_worker(work, done, self.rf_op_label)
        return False

    @staticmethod
    def _format_rf_workflows(payload: Any) -> str:
        if not isinstance(payload, dict):
            return str(payload)
        rows = payload.get("workflows")
        if not isinstance(rows, list):
            rows = payload.get("items") if isinstance(payload.get("items"), list) else []
        count = payload.get("count", len(rows))
        lines = [f"{count} workflow(s) Riverfield retourné(s) :"]
        for item in rows:
            if not isinstance(item, dict):
                continue
            wid = item.get("id") or item.get("workflow_id") or "?"
            section = item.get("section") or "—"
            name = item.get("name") or ""
            modalities = item.get("modalities") or item.get("modality") or []
            if isinstance(modalities, list):
                mod_text = ",".join(str(m) for m in modalities)
            else:
                mod_text = str(modalities)
            line = f"  {wid}  [{section}] {name}"
            if mod_text:
                line += f"  ({mod_text})"
            lines.append(line)
            summary = item.get("summary") or ""
            if summary:
                lines.append(f"      {str(summary)[:220]}")
            inputs = item.get("inputs")
            if isinstance(inputs, list) and inputs:
                names: list[str] = []
                for entry in inputs[:12]:
                    if isinstance(entry, dict):
                        key = entry.get("id") or entry.get("name")
                        if key:
                            names.append(str(key))
                if names:
                    lines.append("      entrées : " + ", ".join(names) + (" …" if len(inputs) > 12 else ""))
        if not rows:
            lines.append("  (aucun workflow retourné)")
        return "\n".join(lines)

    def _on_rf_workflows_clicked(self, *_args: Any) -> None:
        if self._busy:
            return
        if not self._gateway_daemon_active():
            self._set_status(self.rf_workflows_status, "Le daemon gateway est requis pour interroger le MCP Riverfield.", "error")
            return
        idx = int(self.rf_workflow_modality.get_selected())
        modality = self._rf_modalities[idx] if 0 <= idx < len(self._rf_modalities) else ""
        arguments: dict[str, Any] = {}
        if modality:
            arguments["modality"] = modality
        self._set_busy(True)
        self._set_status(self.rf_workflows_status, "Découverte des workflows Riverfield via MCP…", None)

        def work() -> Any:
            return self._gui_gateway_mcp_call("riverflash_workflows", arguments, timeout=120.0)

        def done(result: Any) -> None:
            text = self._format_rf_workflows(result)
            self.rf_workflows_buffer.set_text(text)
            count = result.get("count") if isinstance(result, dict) else None
            self._set_status(
                self.rf_workflows_status,
                f"{count if count is not None else '?'} workflow(s) chargé(s) depuis le MCP Riverfield.",
                "success",
            )
            self._toast("Workflows Riverfield chargés")

        self._run_worker(work, done, self.rf_workflows_status)

    # ------------------------------------------------------------------
    # Rafraîchissement asynchrone
    # ------------------------------------------------------------------

    def _on_refresh_clicked(self, *_args: Any) -> None:
        if not self._busy:
            self._start_refresh_thread()

    def _start_refresh_thread(self) -> None:
        if self._refreshing:
            return
        self._refreshing = True
        self.res_refresh_spinner.set_visible(True)
        self.res_refresh_spinner.set_spinning(True)
        cfg_snapshot = copy.deepcopy(self.cfg)
        npu_seq = self._npu_config_seq
        npu_catalog = self.npu_catalog

        def worker() -> None:
            report: dict[str, Any] | None = None
            extra: dict[str, Any] = {}
            error: str | None = None
            try:
                report = core.status_report(cfg_snapshot)
                import brlauncher_gateway as gateway
                import brlauncher_riverflash as riverflash

                extra["gateway"] = gateway.gateway_status(cfg_snapshot)
                try:
                    import brlauncher_gufo as gufo_mod
                    extra["gufo_rows"] = gufo_mod.list_variants(cfg_snapshot)
                    extra["gufo_status"] = gufo_mod.status(cfg_snapshot, query_health=False)
                    extra["omni_status"] = gufo_mod.omni_status(cfg_snapshot, query_health=False)
                except Exception as gufo_error:  # pragma: no cover - défense UI
                    extra["gufo_error"] = str(gufo_error)
                try:
                    extra["riverflash"] = riverflash.RiverFlashManager(cfg_snapshot, None).status()
                except Exception as rf_error:  # pragma: no cover - défense UI
                    extra["riverflash"] = {"ok": False, "error": str(rf_error), "freefield": {}}
                try:
                    import brlauncher_harness as harness_mod

                    extra["harness"] = harness_mod.HarnessManager(cfg_snapshot).status()
                except Exception as harness_error:  # pragma: no cover - défense UI
                    extra["harness"] = {"ok": False, "error": str(harness_error), "running": False}
                try:
                    selection = npu_mod.npu_selection(cfg_snapshot, npu_catalog)
                    extra["npu_selection"] = selection
                    extra["npu_models"] = npu_mod.list_npu_models(
                        cfg_snapshot, npu_catalog, selection=selection
                    )
                    extra["npu_seq"] = npu_seq
                except Exception as npu_error:  # pragma: no cover - défense UI
                    extra["npu_error"] = str(npu_error)
            except Exception as exc:  # pragma: no cover - défense UI
                error = f"{type(exc).__name__}: {exc}"
            GLib.idle_add(self._apply_refresh, report, error, extra)

        threading.Thread(target=worker, daemon=True, name="brlauncher-refresh").start()

    def _apply_refresh(
        self,
        report: dict[str, Any] | None,
        error: str | None,
        extra: dict[str, Any] | None = None,
    ) -> bool:
        self._refreshing = False
        self.res_refresh_spinner.set_spinning(False)
        self.res_refresh_spinner.set_visible(False)
        if extra:
            self.gateway_status = extra.get("gateway") or {}
            self.riverflash_status = extra.get("riverflash") or {}
            self.harness_status = extra.get("harness") or {}
            if (
                isinstance(extra.get("npu_selection"), dict)
                and isinstance(extra.get("npu_models"), list)
                and not self._npu_downloading
                and extra.get("npu_seq") == self._npu_config_seq
            ):
                self._apply_npu_data(extra["npu_models"], extra["npu_selection"])
        if error or report is None:
            self.res_label.set_text(f"Ressources : erreur de rafraîchissement — {error or 'inconnue'}")
            self._initial_refresh_done = True
            self._update_halogen_detail()
            self._update_deepriver_detail()
            self._update_gufo_detail()
            self._update_services_detail()
            self._update_npu_controls()
            self._update_riverfield_detail()
            if self._smoke_ms > 0 and not self._smoke_reported:
                print(f"GUI_SMOKE_REFRESH_ERROR {error}", flush=True)
                self._smoke_reported = True
            return False

        self.report = report
        self.hal_status = report.get("halogen") or {}
        self.dr_status = report.get("deepriver") or {}
        if extra:
            self.gufo_rows = extra.get("gufo_rows") or self.gufo_rows
            self.gufo_status = extra.get("gufo_status") or self.gufo_status
            self.omni_status = extra.get("omni_status") or self.omni_status
            self._gufo_rows_by_key = {row["key"]: row for row in self.gufo_rows}
            self._populate_gufo_list()
        self._initial_refresh_done = True
        res = report.get("resources") or {}
        memlock = res.get("hard_memlock_bytes")
        self.res_label.set_text(
            f"RAM : {float(res.get('mem_available_gib') or 0):.1f} / {float(res.get('mem_total_gib') or 0):.1f} GiB disponibles"
            f"   •   GTT : {float(res.get('gtt_free_gib') or 0):.1f} / {float(res.get('gtt_total_gib') or 0):.1f} GiB libres"
            f" (utilisés {float(res.get('gtt_used_gib') or 0):.1f} GiB)"
            f"   •   VRAM : {float(res.get('vram_used_gib') or 0):.1f} / {float(res.get('vram_total_gib') or 0):.1f} GiB"
            f"   •   memlock max : {memlock}"
        )
        blockers = report.get("guard_blockers") or []
        workloads = report.get("gpu_workloads") or []
        containers = report.get("containers") or []
        summary = (
            f"Garde-fous globaux : {len(blockers)} blocage(s) · {len(workloads)} processus GPU (KFD)"
            f" · conteneurs actifs : {', '.join(c.get('name', '?') for c in containers) or 'aucun'}"
            " · un seul gros moteur à la fois (RAM/GTT, ports réservés 8731/8741/8091/8092)."
        )
        self.guard_label.set_text(summary)
        self._update_halogen_detail()
        self._update_deepriver_detail()
        self._update_gufo_detail()
        self._update_services_detail()
        self._update_riverfield_detail()
        self._update_harness_detail()
        if self._smoke_ms > 0 and not self._smoke_reported:
            self._smoke_reported = True
            rf_summary = (self.riverflash_status or {}).get("apps_summary") or {}
            print(
                "GUI_SMOKE_OK hal_rows=%d dr_rows=%d gufo_rows=%d hal_blockers=%d dr_blockers=%d"
                " npu_rows=%d npu_ready=%d npu_selected=%d rf_apps=%d rf_ready=%d rf_freefield=%d"
                " hal_update_btns=%d hal_download_btns=%d"
                % (
                    len(self.hal_rows),
                    len(self.dr_rows),
                    len(self.gufo_rows),
                    len(blockers),
                    len(core.guard_blockers(self.cfg, engine="deepriver", hal_status=self.hal_status)),
                    len(self.npu_rows),
                    sum(1 for row in self.npu_rows if row.get("ready")),
                    sum(1 for row in self.npu_rows if row.get("selected")),
                    int(rf_summary.get("total") or 0),
                    int(rf_summary.get("ready") or 0),
                    int(bool(((self.riverflash_status or {}).get("freefield") or {}).get("running"))),
                    int(hasattr(self, "hal_update_check_btn"))
                    + int(hasattr(self, "hal_update_apply_btn")),
                    int(hasattr(self, "hal_download_btn"))
                    + int(hasattr(self, "hal_cancel_download_btn")),
                ),
                flush=True,
            )
        return False

    # ------------------------------------------------------------------
    # Opérations Halogen
    # ------------------------------------------------------------------

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        for spinner in (
            self.hal_spinner,
            self.dr_spinner,
            self.gufo_spinner,
            self.gw_spinner,
            self.rf_spinner,
            self.harness_spinner,
        ):
            spinner.set_visible(busy)
            spinner.set_spinning(busy)
        self.hal_listbox.set_sensitive(not busy)
        self.dr_listbox.set_sensitive(not busy)
        self.gufo_listbox.set_sensitive(not busy)
        if busy:
            for btn in (
                self.hal_start_btn,
                self.hal_stop_btn,
                self.hal_download_btn,
                self.hal_update_check_btn,
                self.hal_update_apply_btn,
                self.dr_start_btn,
                self.dr_stop_btn,
                self.gufo_start_btn,
                self.gufo_stop_btn,
                self.gufo_download_btn,
                self.gufo_update_check_btn,
                self.gufo_update_apply_btn,
                self.gw_start_btn,
                self.gw_stop_btn,
            ):
                btn.set_sensitive(False)
        else:
            self.hal_update_check_btn.set_sensitive(True)
            self.hal_update_apply_btn.set_sensitive(True)
            self._update_halogen_detail()
            self._update_deepriver_detail()
            self._update_services_detail()
        self._update_npu_controls()
        rf = self.riverflash_status or {}
        self._set_rf_controls(
            daemon_running=bool((self.gateway_status or {}).get("daemon_running")),
            ff=rf.get("freefield") or {},
            gw=self.gateway_status or {},
            busy=busy,
        )
        self._set_harness_controls(busy=busy)

    def _confirm(
        self,
        heading: str,
        body: str,
        confirm_label: str,
        callback: Callable[[], None],
        destructive: bool = False,
    ) -> None:
        dialog = Adw.AlertDialog()
        dialog.set_heading(heading)
        dialog.set_body(body)
        dialog.add_response("cancel", "Annuler")
        dialog.add_response("confirm", confirm_label)
        try:
            appearance = (
                Adw.ResponseAppearance.DESTRUCTIVE
                if destructive
                else Adw.ResponseAppearance.SUGGESTED
            )
            dialog.set_response_appearance("confirm", appearance)
        except Exception:
            pass
        dialog.set_default_response("cancel")
        dialog.set_close_response("cancel")

        def on_choose(d: Adw.AlertDialog, result: Any) -> None:
            try:
                response = d.choose_finish(result)
            except GLib.Error:
                return
            if response == "confirm":
                callback()

        dialog.choose(self.window, None, on_choose)

    def _run_worker(
        self,
        work: Callable[[], Any],
        on_success: Callable[[Any], None],
        status_label: Gtk.Label,
    ) -> None:
        def worker() -> None:
            try:
                result = work()
            except Exception as exc:
                GLib.idle_add(self._finish_operation, False, str(exc), on_success, status_label)
            else:
                GLib.idle_add(self._finish_operation, True, result, on_success, status_label)

        threading.Thread(target=worker, daemon=True, name="brlauncher-operation").start()

    def _finish_operation(
        self,
        ok: bool,
        payload: Any,
        on_success: Callable[[Any], None],
        status_label: Gtk.Label,
    ) -> bool:
        self._set_busy(False)
        if ok:
            try:
                on_success(payload)
            except Exception as exc:
                self._set_status(status_label, f"Erreur d'affichage du résultat : {exc}", "error")
        else:
            self._set_status(status_label, f"Échec : {payload}", "error")
            self._toast("Opération échouée")
        self._start_refresh_thread()
        return False

    def _on_hal_start_clicked(self, *_args: Any) -> None:
        if self._busy or self._hal_downloading or not self.selected_hal_key:
            return
        self._flush_pending_option_change()
        if self._busy or self._hal_input_error or not self.hal_start_btn.get_sensitive() or not self._hal_spec:
            return
        key = self.selected_hal_key
        spec = self._hal_spec
        est = spec["estimate"]
        prefill_line = (
            f"Prefill Loom : capacité {spec['prefill_capacity']:,} · sortie max : {spec['max_tok']:,}\n"
            if spec.get("prefill_capacity") is not None
            else f"Prefill max : {spec['prefill_max_tok']:,}\n"
        )
        loom_package = spec.get("loom_package") or {}
        package_line = (
            f"Paquet Loom : {loom_package.get('checkpoint')} "
            f"(preset {loom_package.get('preset')})\n"
            if loom_package
            else ""
        )
        body = (
            f"Variante : {key}\n"
            f"Modèle DSH : {spec['model_id']}\n"
            f"API : http://127.0.0.1:{spec['api_port']}/v1\n"
            f"Contexte {spec['context']:,} · slots KV {spec['slots']} · pool KV {spec['pool']:,}\n"
            f"{prefill_line}"
            f"{package_line}"
            f"Estimation mémoire : {est['total_gib']:.1f} GiB (GPU/GTT {est['gpu_gib']:.1f} GiB)\n"
            f"Conteneur dédié : {spec['container_name']} (image {spec['image']}, --pull=never)."
        )
        self._confirm(
            f"Démarrer Halogen — {spec['label']} ?",
            body,
            "Démarrer",
            lambda: self._do_hal_start(key),
        )

    def _do_hal_start(self, key: str) -> None:
        self._set_busy(True)
        self._set_status(self.hal_op_label, "Démarrage du conteneur Halogen…", None)
        cfg_snapshot = copy.deepcopy(self.cfg)
        local_images = list(self.local_images)
        catalog = copy.deepcopy(self.catalog)

        def work() -> Any:
            return core.start_halogen(
                key, cfg_snapshot, catalog=catalog, local_images=local_images, require_ready=True
            )

        def done(result: Any) -> None:
            record = result["record"]
            self._set_status(
                self.hal_op_label,
                (
                    f"Halogen démarré : {record['model_id']} sur http://127.0.0.1:{record['api_port']}/v1 "
                    f"(conteneur {record['container_name']}, id {str(record['container_id'])[:12]})."
                ),
                "success",
            )
            self._toast("Halogen démarré")

        self._run_worker(work, done, self.hal_op_label)

    def _on_hal_stop_clicked(self, *_args: Any) -> None:
        if self._busy or self._hal_downloading:
            return
        hal = self.hal_status or {}
        if not hal.get("owned"):
            return
        container = hal.get("container") or {}
        body = (
            f"Conteneur possédé : {hal.get('container_name')} "
            f"(id {str(container.get('id') or '')[:12]}, variante {hal.get('variant')}).\n"
            "Le conteneur sera arrêté puis retiré. Workspace et tout conteneur non possédé ne sont jamais ciblés."
        )
        self._confirm(
            "Arrêter Halogen launcher ?",
            body,
            "Arrêter",
            self._do_hal_stop,
            destructive=True,
        )

    def _do_hal_stop(self) -> None:
        self._set_busy(True)
        self._set_status(self.hal_op_label, "Arrêt du conteneur Halogen possédé…", None)
        cfg_snapshot = copy.deepcopy(self.cfg)

        def work() -> Any:
            return core.stop_halogen(cfg_snapshot)

        def done(result: Any) -> None:
            if result.get("already_stopped"):
                message = result.get("message") or "Conteneur déjà arrêté ; état nettoyé."
            else:
                message = f"Halogen arrêté et conteneur {str(result.get('container_id') or '')[:12]} retiré."
            self._set_status(self.hal_op_label, message, "success")
            self._toast("Halogen arrêté")

        self._run_worker(work, done, self.hal_op_label)

    # ------------------------------------------------------------------
    # Mise à jour de l'image Halogen (runtime uniquement)
    # ------------------------------------------------------------------

    def _format_halogen_update_check(self, check: dict[str, Any]) -> tuple[str, str | None]:
        current = check.get("currentVersion") or "aucune"
        latest = check.get("latestVersion") or "inconnue"
        warning = str(check.get("warning") or "")
        if warning and not check.get("updateAvailable"):
            return f"Vérification impossible : {warning}. Poids préservés.", "error"
        if check.get("updateAvailable"):
            installed = (
                "déjà présente localement"
                if check.get("latestImageInstalled")
                else "à télécharger après confirmation"
            )
            return (
                f"Mise à jour disponible : version {current} → {latest} "
                f"({check.get('latestImage') or 'image'} ; {installed}). "
                f"Le conteneur actif n'est pas redémarré ; poids préservés dans {check.get('modelDir')}.",
                None,
            )
        if check.get("imageInstalled"):
            return (
                f"Image à jour : version {current} ({check.get('currentImage')}). "
                "Aucun téléchargement nécessaire ; poids préservés.",
                "success",
            )
        return (
            f"Image locale absente pour la version {current or 'inconnue'} : "
            "la mise à jour réinstallera cette version après confirmation.",
            "warning",
        )

    def _reload_halogen_rows(self) -> None:
        try:
            self.local_images = core.local_halogen_images()
        except Exception:
            pass
        self.hal_rows = core.list_halogen(
            self.cfg, catalog=self.catalog, local_images=self.local_images
        )
        self._hal_rows_by_key = {row["key"]: row for row in self.hal_rows}
        was_loading = self._loading
        self._loading = True
        try:
            self._populate_halogen_list()
            selected_row = None
            for row, key in self._hal_row_keys.items():
                if key == self.selected_hal_key:
                    selected_row = row
                    break
            if selected_row is None and self.hal_rows:
                self.selected_hal_key = self.hal_rows[0]["key"]
                for row, key in self._hal_row_keys.items():
                    if key == self.selected_hal_key:
                        selected_row = row
                        break
            if selected_row is not None:
                self.hal_listbox.select_row(selected_row)
        finally:
            self._loading = was_loading
        self._update_halogen_detail()

    def _on_hal_download_clicked(self, *_args: Any) -> None:
        if self._busy or self._hal_downloading:
            return
        key = self.selected_hal_key
        data = self._hal_rows_by_key.get(key) if key else None
        if not key or not data:
            return
        if data.get("launchable") is False:
            reason = data.get("unavailable_reason") or "variante non lançable"
            self._set_status(
                self.hal_download_label,
                f"Téléchargement indisponible : {reason}",
                "warning",
            )
            self._toast("Variante non lançable : téléchargement indisponible")
            return
        if not data.get("downloadable"):
            reason = data.get("download_reason") or "plan de bundle indisponible"
            self._set_status(
                self.hal_download_label,
                f"Téléchargement indisponible : {reason}",
                "warning",
            )
            self._toast("Téléchargement indisponible pour cette variante")
            return
        try:
            plan = core.halogen_download_plan(key, self.catalog)
        except core.LauncherError as exc:
            self._set_status(self.hal_download_label, str(exc), "error")
            self._toast("Plan de téléchargement indisponible")
            return
        if plan.get("problems"):
            self._set_status(
                self.hal_download_label,
                "Téléchargement refusé, fichiers existants préservés :\n  - "
                + "\n  - ".join(str(item) for item in plan["problems"]),
                "error",
            )
            self._toast("Téléchargement bloqué par un conflit de fichiers")
            return
        if plan.get("complete"):
            self._set_status(
                self.hal_download_label,
                f"Tous les fichiers sont déjà vérifiés ({plan['files_total']} fichier(s), "
                f"{core.format_bytes(plan['bytes_total'])}) dans {plan['model_dir']}.",
                "success",
            )
            self._toast("Poids Halogen déjà vérifiés")
            return
        pending_entries = [
            entry
            for entry in plan["entries"]
            if entry["state"] not in ("verified", "local_reuse")
        ]
        assets = sum(
            1
            for entry in pending_entries
            if entry["state"] in ("missing", "local_check")
            and entry["source"] == "asset"
        )
        body = (
            f"Variante : {plan['label']} ({plan['key']})\n"
            f"Destination : {plan['model_dir']}\n"
            f"Fichiers en attente : {plan['files_pending']} / {plan['files_total']} "
            f"({core.format_bytes(plan['bytes_pending'])})\n"
            f"À télécharger/copier : {plan['files_download']} "
            f"(dont {assets} asset(s) local(aux)) · à vérifier : {plan['files_verify']}\n\n"
            "Reprise via .partial + Range HTTP, vérification taille + SHA-256 avant "
            "publication atomique et reçu .verified.json. Les fichiers existants en "
            "conflit ne sont jamais écrasés. Aucun conteneur n'est démarré ni arrêté."
        )
        self._confirm(
            "Télécharger les poids Halogen manquants ?",
            body,
            "Télécharger",
            lambda: self._start_hal_download(key),
        )

    def _start_hal_download(self, key: str) -> None:
        if self._busy or self._hal_downloading:
            return
        cfg_snapshot = copy.deepcopy(self.cfg)
        catalog_snapshot = copy.deepcopy(self.catalog)
        try:
            task = core.HalogenDownloadTask(
                key,
                cfg=cfg_snapshot,
                catalog=catalog_snapshot,
                allow_download=True,
            )
        except Exception as error:
            self._toast(f"Préparation du téléchargement impossible : {error}")
            return
        self._hal_download_task = task
        self._hal_downloading = True
        self._hal_download_progress = task.snapshot()
        self.hal_download_progress.set_visible(True)
        self.hal_download_progress.set_fraction(0.0)
        self.hal_cancel_download_btn.set_sensitive(True)
        self.hal_download_btn.set_sensitive(False)
        self.hal_download_btn.set_tooltip_text("Téléchargement des poids Halogen en cours…")
        self.hal_start_btn.set_sensitive(False)
        self.hal_stop_btn.set_sensitive(False)
        self.hal_update_check_btn.set_sensitive(False)
        self.hal_update_apply_btn.set_sensitive(False)
        self._set_status(
            self.hal_download_label,
            "Préparation du téléchargement des poids Halogen…",
            None,
        )

        def on_progress(snapshot: dict[str, Any]) -> None:
            GLib.idle_add(self._apply_hal_download_progress, snapshot)

        def worker() -> None:
            try:
                result = task.run(progress=on_progress)
            except Exception as error:
                result = {
                    "ok": False,
                    "cancelled": False,
                    "errors": [str(error)],
                    "key": key,
                    "files_total": 0,
                    "files_done": 0,
                    "files_downloaded": 0,
                    "files_assets": 0,
                    "files_reused": 0,
                    "bytes_total": 0,
                    "bytes_done": 0,
                    "ready": False,
                    "missing": [],
                    "problems": [],
                }
            GLib.idle_add(self._finish_hal_download, result)

        threading.Thread(
            target=worker, daemon=True, name="brlauncher-halogen-download"
        ).start()

    def _apply_hal_download_progress(self, snapshot: dict[str, Any]) -> bool:
        if not self._hal_downloading:
            return False
        self._hal_download_progress = dict(snapshot)
        percent = max(0.0, min(100.0, float(snapshot.get("percent") or 0.0)))
        self.hal_download_progress.set_fraction(percent / 100.0)
        phase = str(snapshot.get("phase") or "")
        detail = str(snapshot.get("detail") or "")
        text = f"{phase} — {percent:.1f}%"
        if detail:
            text += f" — {detail}"
        self._set_status(self.hal_download_label, text, None)
        return False

    def _on_hal_cancel_download_clicked(self, *_args: Any) -> None:
        if not self._hal_downloading or self._hal_download_task is None:
            return
        self._hal_download_task.cancel()
        self.hal_cancel_download_btn.set_sensitive(False)
        self._set_status(
            self.hal_download_label,
            "Annulation demandée — fichiers partiels conservés pour reprise…",
            "warning",
        )

    def _finish_hal_download(self, result: dict[str, Any]) -> bool:
        self._hal_downloading = False
        self._hal_download_task = None
        result = dict(result or {})
        self._hal_download_progress = result
        ok = bool(result.get("ok"))
        cancelled = bool(result.get("cancelled"))
        errors = [str(error) for error in (result.get("errors") or [])]
        downloaded = int(result.get("files_downloaded") or 0)
        assets = int(result.get("files_assets") or 0)
        reused = int(result.get("files_reused") or 0)
        bytes_total = float(result.get("bytes_total") or 0)
        bytes_done = float(result.get("bytes_done") or 0)
        if ok:
            fraction = 1.0
            message = (
                f"Téléchargement Halogen terminé : {downloaded} fichier(s) téléchargé(s), "
                f"{assets} copié(s) depuis les assets locaux, {reused} déjà vérifié(s) — "
                f"variante {'prête' if result.get('ready') else 'encore incomplète'}."
            )
            kind = "success"
            self._toast("Téléchargement Halogen terminé")
        elif cancelled:
            fraction = min(1.0, bytes_done / bytes_total) if bytes_total > 0 else 0.0
            message = "Téléchargement Halogen annulé — fichiers partiels conservés pour reprise."
            kind = "warning"
            self._toast("Téléchargement Halogen annulé")
        else:
            fraction = min(1.0, bytes_done / bytes_total) if bytes_total > 0 else 0.0
            message = "Téléchargement Halogen en échec : " + (
                " ; ".join(errors) if errors else "erreur inconnue"
            )
            kind = "error"
            self._toast("Téléchargement Halogen en échec")
        self.hal_download_progress.set_fraction(fraction)
        self.hal_cancel_download_btn.set_sensitive(False)
        self.hal_update_check_btn.set_sensitive(True)
        self.hal_update_apply_btn.set_sensitive(True)
        self._reload_halogen_rows()
        self._set_status(self.hal_download_label, message, kind)
        return False

    def _on_hal_check_update_clicked(self, *_args: Any) -> None:
        if self._busy or self._hal_downloading:
            return
        self._set_busy(True)
        self._set_status(self.hal_update_label, "Vérification des tags de l'image Halogen…", None)
        cfg_snapshot = copy.deepcopy(self.cfg)
        catalog = copy.deepcopy(self.catalog)

        def work() -> Any:
            return core.halogen_check_update(cfg_snapshot, catalog)

        def done(result: Any) -> None:
            self.hal_update_info = result
            text, kind = self._format_halogen_update_check(result)
            self._set_status(self.hal_update_label, text, kind)
            self._toast("Vérification Halogen terminée")

        self._run_worker(work, done, self.hal_update_label)

    def _on_hal_update_clicked(self, *_args: Any) -> None:
        if self._busy or self._hal_downloading:
            return
        self._set_busy(True)
        self._set_status(self.hal_update_label, "Vérification de la version Halogen…", None)
        cfg_snapshot = copy.deepcopy(self.cfg)
        catalog = copy.deepcopy(self.catalog)

        def work() -> Any:
            return core.halogen_check_update(cfg_snapshot, catalog)

        def done(result: Any) -> None:
            self.hal_update_info = result
            plan = core.halogen_update_plan(result, catalog)
            if plan["status"] == "check-failed":
                text, kind = self._format_halogen_update_check(result)
                self._set_status(self.hal_update_label, text, kind or "error")
                self._toast("Vérification Halogen échouée")
                return
            if plan["status"] == "current":
                text, kind = self._format_halogen_update_check(result)
                self._set_status(self.hal_update_label, text, kind)
                self._toast("Image Halogen déjà à jour")
                return
            if plan["needsPull"]:
                body = (
                    f"Version enregistrée : {result.get('currentVersion') or 'aucune'} → {plan['targetVersion']}.\n"
                    f"Image à télécharger : {plan['targetImage']} (podman pull).\n"
                    "Le conteneur Halogen actif n'est ni arrêté ni redémarré.\n"
                    f"Les poids dans {result.get('modelDir')} ne sont jamais modifiés ni téléchargés."
                )
                self._confirm(
                    "Mettre à jour l'image Halogen ?",
                    body,
                    "Télécharger et enregistrer",
                    lambda: self._do_hal_update(allow_pull=True),
                )
                return
            self._do_hal_update(allow_pull=False)

        self._run_worker(work, done, self.hal_update_label)

    def _do_hal_update(self, *, allow_pull: bool) -> None:
        if self._busy or self._hal_downloading:
            return
        self._set_busy(True)
        self._set_status(
            self.hal_update_label,
            (
                "Mise à jour de l'image Halogen (téléchargement du runtime uniquement)…"
                if allow_pull
                else "Enregistrement de l'image Halogen locale…"
            ),
            None,
        )
        cfg_snapshot = copy.deepcopy(self.cfg)
        catalog = copy.deepcopy(self.catalog)

        def work() -> Any:
            return core.halogen_perform_update(
                cfg_snapshot, catalog, allow_pull=allow_pull
            )

        def done(result: Any) -> None:
            self.hal_update_info = result
            status = result.get("status")
            if status == "updated":
                pulled = "téléchargée" if result.get("pulled") else "déjà présente"
                self._set_status(
                    self.hal_update_label,
                    (
                        f"Image Halogen {result.get('currentVersion')} enregistrée "
                        f"({result.get('currentImage')}, {pulled}). "
                        "Le conteneur actif n'a pas été redémarré ; poids préservés."
                    ),
                    "success",
                )
                self._toast("Image Halogen mise à jour")
                self._reload_halogen_rows()
            elif status == "current":
                text, kind = self._format_halogen_update_check(result)
                self._set_status(self.hal_update_label, text, kind)
                self._toast("Image Halogen déjà à jour")
            else:
                text, _kind = self._format_halogen_update_check(result)
                self._set_status(self.hal_update_label, text, "error")
                self._toast("Mise à jour Halogen échouée")

        self._run_worker(work, done, self.hal_update_label)

    # ------------------------------------------------------------------
    # Opérations DeepRiver
    # ------------------------------------------------------------------

    def _on_dr_start_clicked(self, *_args: Any) -> None:
        if self._busy or not self.selected_dr_id:
            return
        data = self._dr_rows_by_id.get(self.selected_dr_id)
        if not data:
            return
        port = int((self.cfg.get("deepriver") or {}).get("port") or 8092)
        body = (
            f"Profil : {data['id']} ({data.get('label')})\n"
            f"Nom servi / modèle DSH : {data.get('dsh_id')}\n"
            f"Contexte : {int(data.get('context_window') or 0):,} tokens\n"
            f"API : http://127.0.0.1:{port}/v1\n"
            "Le chargement des poids peut prendre plusieurs minutes ; la commande attend /ready."
        )
        self._confirm(
            f"Démarrer DeepRiver — {data.get('label') or data['id']} ?",
            body,
            "Démarrer",
            lambda: self._do_dr_start(str(data["id"])),
        )

    def _do_dr_start(self, profile_id: str) -> None:
        self._set_busy(True)
        self._set_status(self.dr_op_label, "Démarrage DeepRiver (chargement des poids)…", None)
        cfg_snapshot = copy.deepcopy(self.cfg)

        def progress(line: str) -> None:
            text = line.strip()
            if not text:
                return
            GLib.idle_add(self._set_status, self.dr_op_label, text[-400:], None)

        def work() -> Any:
            return core.deepriver_start(profile_id, cfg_snapshot, progress=progress)

        def done(result: Any) -> None:
            record = result["record"]
            self._set_status(
                self.dr_op_label,
                (
                    f"DeepRiver démarré : pid {record['pid']}, profil {record['profile']}, "
                    f"modèle {record['model_id']!r} sur http://127.0.0.1:{record['port']}/v1."
                ),
                "success",
            )
            self._toast("DeepRiver démarré")

        self._run_worker(work, done, self.dr_op_label)

    def _on_dr_stop_clicked(self, *_args: Any) -> None:
        if self._busy:
            return
        dr = self.dr_status or {}
        record = dr.get("record")
        if not record or dr.get("identity_conflict"):
            return
        body = (
            f"Instance possédée : pid {record.get('pid')}, profil {record.get('profile')}, "
            f"modèle {record.get('model_id')!r}.\n"
            "L'arrêt passe par stop.sh avec la configuration isolée du launcher ; "
            "Workspace et les processus non possédés ne sont jamais ciblés."
        )
        self._confirm(
            "Arrêter DeepRiver launcher ?",
            body,
            "Arrêter",
            self._do_dr_stop,
            destructive=True,
        )

    def _do_dr_stop(self) -> None:
        self._set_busy(True)
        self._set_status(self.dr_op_label, "Arrêt de l'instance DeepRiver possédée…", None)
        cfg_snapshot = copy.deepcopy(self.cfg)

        def work() -> Any:
            return core.deepriver_stop(cfg_snapshot)

        def done(result: Any) -> None:
            if result.get("already_stopped"):
                message = result.get("message") or "Processus déjà absent ; état nettoyé."
            else:
                message = f"DeepRiver arrêté (pid {result.get('pid')})."
            self._set_status(self.dr_op_label, message, "success")
            self._toast("DeepRiver arrêté")

        self._run_worker(work, done, self.dr_op_label)

    # ------------------------------------------------------------------
    # Opérations Gufo
    # ------------------------------------------------------------------

    def _on_gufo_start_clicked(self, *_args: Any) -> None:
        if self._busy or not self.selected_gufo_key:
            return
        data = self._gufo_rows_by_key.get(self.selected_gufo_key) or {}
        body = (
            f"Preset : {data.get('label') or self.selected_gufo_key}\n"
            f"Modèle DSH : {self.selected_gufo_key}\n"
            "Le conteneur Gufo possédé sera démarré sur le port dédié 8744."
        )
        self._confirm(
            f"Démarrer Gufo — {data.get('label') or self.selected_gufo_key} ?",
            body,
            "Démarrer",
            lambda: self._do_gufo_start(str(self.selected_gufo_key)),
        )

    def _do_gufo_start(self, key: str) -> None:
        self._set_busy(True)
        self._set_status(self.gufo_op_label, "Démarrage Gufo…", None)
        cfg_snapshot = copy.deepcopy(self.cfg)

        def work() -> Any:
            return gufo_mod.start(key, cfg_snapshot, overrides=self.gufo_overrides)

        def done(result: Any) -> None:
            record = result["record"]
            self._set_status(
                self.gufo_op_label,
                f"Gufo démarré : variante {record['variant']}, API http://127.0.0.1:{record['api_port']}/v1.",
                "success",
            )
            self._toast("Gufo démarré")

        self._run_worker(work, done, self.gufo_op_label)

    def _on_gufo_stop_clicked(self, *_args: Any) -> None:
        if self._busy:
            return
        self._confirm(
            "Arrêter Gufo launcher ?",
            "Le conteneur Gufo possédé sera arrêté et retiré ; les poids ne sont pas modifiés.",
            "Arrêter",
            self._do_gufo_stop,
            destructive=True,
        )

    def _do_gufo_stop(self) -> None:
        self._set_busy(True)
        self._set_status(self.gufo_op_label, "Arrêt du conteneur Gufo possédé…", None)
        cfg_snapshot = copy.deepcopy(self.cfg)

        def work() -> Any:
            return gufo_mod.stop(cfg_snapshot)

        def done(result: Any) -> None:
            self._set_status(self.gufo_op_label, result.get("message") or "Gufo arrêté.", "success")
            self._toast("Gufo arrêté")

        self._run_worker(work, done, self.gufo_op_label)

    def _on_gufo_download_clicked(self, *_args: Any) -> None:
        if self._busy or not self.selected_gufo_key:
            return
        data = self._gufo_rows_by_key.get(self.selected_gufo_key) or {}
        self._confirm(
            f"Télécharger les fichiers manquants de « {data.get('label') or self.selected_gufo_key} » ?",
            "Les fichiers existants en conflit ne sont jamais écrasés. Les transferts sont reprenables et vérifiés par SHA-256.",
            "Télécharger",
            lambda: self._do_gufo_download(str(self.selected_gufo_key)),
        )

    def _do_gufo_download(self, key: str) -> None:
        self._set_busy(True)
        self._set_status(self.gufo_op_label, "Téléchargement Gufo…", None)
        cfg_snapshot = copy.deepcopy(self.cfg)

        def work() -> Any:
            return gufo_mod.download(key, cfg_snapshot, allow_download=True)

        def done(result: Any) -> None:
            self._set_status(
                self.gufo_op_label,
                f"Téléchargement terminé : {result.get('files_downloaded', 0)} fichier(s) téléchargé(s).",
                "success",
            )
            self._toast("Téléchargement Gufo terminé")

        self._run_worker(work, done, self.gufo_op_label)

    def _on_gufo_check_update_clicked(self, *_args: Any) -> None:
        if self._busy:
            return
        self._set_status(self.gufo_update_label, "Vérification de la version Gufo…", None)
        cfg_snapshot = copy.deepcopy(self.cfg)

        def work() -> Any:
            return gufo_mod.check_update(cfg_snapshot)

        def done(result: Any) -> None:
            self.gufo_update_info = result
            self._set_status(
                self.gufo_update_label,
                f"Gufo courant {result.get('currentVersion')} · dernier {result.get('latestVersion')} · "
                f"mise à jour={'oui' if result.get('updateAvailable') else 'non'}",
                "success" if result.get("updateAvailable") else None,
            )

        self._run_worker(work, done, self.gufo_update_label)

    def _on_gufo_update_clicked(self, *_args: Any) -> None:
        if self._busy:
            return
        self._confirm(
            "Mettre à jour l'image Gufo ?",
            "Le conteneur actif et les poids ne sont jamais modifiés. Le pull nécessite une confirmation explicite.",
            "Mettre à jour",
            self._do_gufo_update,
        )

    def _do_gufo_update(self) -> None:
        self._set_busy(True)
        self._set_status(self.gufo_update_label, "Mise à jour de l'image Gufo…", None)
        cfg_snapshot = copy.deepcopy(self.cfg)

        def work() -> Any:
            return gufo_mod.perform_update(cfg_snapshot, allow_pull=True)

        def done(result: Any) -> None:
            self._set_status(
                self.gufo_update_label,
                f"Image Gufo mise à jour : {result.get('currentVersion')}",
                "success",
            )
            self._toast("Image Gufo mise à jour")

        self._run_worker(work, done, self.gufo_update_label)

    # ------------------------------------------------------------------
    # Opérations Gateway / NPU
    # ------------------------------------------------------------------

    def _on_gw_start_clicked(self, *_args: Any) -> None:
        if self._busy:
            return
        cfg_snapshot = copy.deepcopy(self.cfg)
        gw = cfg_snapshot.get("gateway") or {}
        npu = cfg_snapshot.get("npu") or {}
        body = (
            f"LLM OpenAI-compatible : http://127.0.0.1:{gw.get('port') or 8740}/v1\n"
            f"Proxy NPU : http://127.0.0.1:{npu.get('port') or 8742} · MCP : http://127.0.0.1:{gw.get('mcp_port') or 8743}/mcp\n"
            "Le daemon démarre à vide (aucun moteur lourd chargé). Halogen ou DeepRiver "
            "seront chargés à la première requête via le gateway, et les boutons manuels "
            "restent utilisables."
        )
        self._confirm(
            "Démarrer le daemon gateway du launcher ?",
            body,
            "Démarrer",
            self._do_gw_start,
        )

    def _do_gw_start(self) -> None:
        self._set_busy(True)
        self._set_status(self.gw_op_label, "Démarrage du daemon gateway (gateway, NPU, MCP)…", None)
        cfg_snapshot = copy.deepcopy(self.cfg)

        def work() -> Any:
            import brlauncher_gateway as gateway

            return gateway.start_gateway(cfg_snapshot)

        def done(result: Any) -> None:
            self._set_status(
                self.gw_op_label,
                f"Daemon gateway actif (pid {result.get('pid')})."
                if not result.get("already_running")
                else f"Daemon gateway déjà actif (pid {result.get('pid')}).",
                "success",
            )
            self._toast("Daemon gateway démarré")

        self._run_worker(work, done, self.gw_op_label)

    def _on_gw_stop_clicked(self, *_args: Any) -> None:
        if self._busy:
            return
        body = (
            "Le daemon gateway possédé par le launcher sera arrêté : le worker NPU possédé est arrêté, "
            "le bail GPU du launcher est libéré et Freefield n'est arrêté que si le launcher l'a démarré "
            "(un rendu actif est laissé en cours pour reprise au prochain démarrage).\n"
            "Aucun conteneur Halogen/DeepRiver manuel n'est arrêté par cette action."
        )
        self._confirm(
            "Arrêter le daemon gateway du launcher ?",
            body,
            "Arrêter",
            self._do_gw_stop,
            destructive=True,
        )

    def _do_gw_stop(self) -> None:
        self._set_busy(True)
        self._set_status(self.gw_op_label, "Arrêt du daemon gateway possédé…", None)
        cfg_snapshot = copy.deepcopy(self.cfg)

        def work() -> Any:
            import brlauncher_gateway as gateway

            return gateway.stop_gateway(cfg_snapshot)

        def done(result: Any) -> None:
            message = (
                f"Daemon gateway arrêté (pid {result.get('pid')})."
                if result.get("stopped")
                else result.get("message") or "Aucun daemon arrêté."
            )
            self._set_status(self.gw_op_label, message, "success")
            self._toast("Daemon gateway arrêté")

        self._run_worker(work, done, self.gw_op_label)

    # ------------------------------------------------------------------
    # Journaux
    # ------------------------------------------------------------------

    def _on_hal_logs_expanded(self, expander: Gtk.Expander, _pspec: Any) -> None:
        if expander.get_expanded():
            self._refresh_halogen_logs()

    def _on_dr_logs_expanded(self, expander: Gtk.Expander, _pspec: Any) -> None:
        if expander.get_expanded():
            self._refresh_deepriver_logs()

    def _refresh_halogen_logs(self) -> None:
        cfg_snapshot = copy.deepcopy(self.cfg)
        self.hal_logs_buffer.set_text("(chargement des journaux Halogen…)")

        def worker() -> None:
            try:
                text = core.halogen_logs(cfg_snapshot, lines=400)
            except Exception as exc:
                text = f"(journaux Halogen indisponibles : {exc})"
            GLib.idle_add(self._set_hal_logs, text)

        threading.Thread(target=worker, daemon=True, name="brlauncher-hal-logs").start()

    def _set_hal_logs(self, text: str) -> bool:
        self.hal_logs_buffer.set_text(text)
        self.hal_logs_view.scroll_to_iter(self.hal_logs_buffer.get_end_iter(), 0.0, False, 0.0, 0.0)
        return False

    def _refresh_deepriver_logs(self) -> None:
        cfg_snapshot = copy.deepcopy(self.cfg)
        self.dr_logs_buffer.set_text("(chargement des journaux DeepRiver…)")

        def worker() -> None:
            try:
                text = core.deepriver_logs(cfg_snapshot, lines=400)
            except Exception as exc:
                text = f"(journaux DeepRiver indisponibles : {exc})"
            GLib.idle_add(self._set_dr_logs, text)

        threading.Thread(target=worker, daemon=True, name="brlauncher-dr-logs").start()

    def _set_dr_logs(self, text: str) -> bool:
        self.dr_logs_buffer.set_text(text)
        self.dr_logs_view.scroll_to_iter(self.dr_logs_buffer.get_end_iter(), 0.0, False, 0.0, 0.0)
        return False


def main(argv: list[str] | None = None) -> int:
    app = LauncherApp()
    return int(app.run([sys.argv[0]] if argv is None else argv))


if __name__ == "__main__":
    raise SystemExit(main())
