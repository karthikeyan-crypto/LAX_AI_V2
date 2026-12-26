"""Desktop Tkinter GUI for LAX: Animated Avatar, Voice Activity Level Meter, ASR Preview, Chat History, Mic Controls, Settings & Memory Inspector."""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, simpledialog, ttk

from lax.core.config import LaxConfig
from lax.core.ipc import EventType, IpcBus, IpcMessage
from lax.gui.avatar import AvatarCompositor
from lax.memory.db import MemoryDatabase


class LaxDesktopApp:
    """Main Tkinter desktop application running in the main process."""

    def __init__(self, config: LaxConfig, bus: IpcBus) -> None:
        self.config = config
        self.bus = bus
        self.memory_db = MemoryDatabase(config)
        self.owner_label: str = self.config.get_owner_name(default="User")
        self._listening_active: bool = bool(self.config.get("audio", "auto_start_listening", False))
        self._listening_paused: bool = False

        self.root = tk.Tk()
        self.root.title(
            str(
                self.config.get(
                    "gui",
                    "window_title",
                    "LAX — Personal AI Companion | Hybrid Voice AI Desktop Agent",
                )
            )
        )
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        w = min(int(self.config.get("gui", "width", 980)), max(640, screen_w - 40))
        h = min(int(self.config.get("gui", "height", 680)), max(480, screen_h - 80))
        self.root.geometry(f"{w}x{h}")
        self.root.minsize(min(760, w), min(520, h))
        self.root.configure(bg="#0f172a")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.avatar = AvatarCompositor(config)
        self.mic_muted_var = tk.BooleanVar(value=False)
        self.headphone_var = tk.BooleanVar(value=bool(self.config.get("audio", "headphone_mode", False)))
        self.possessive_var = tk.BooleanVar(value=bool(self.config.get("persona", "mild_possessiveness", True)))
        raw_profile = str(self.config.get("persona", "profile", "personal_companion")).strip().lower()
        init_profile = "professional_assistant" if raw_profile == "professional_assistant" else "personal_companion"
        self.profile_var = tk.StringVar(value=init_profile)
        self.state_text_var = tk.StringVar(value="STATE: LISTENING" if self._listening_active else "STATE: IDLE")
        self.cloud_status_var = tk.StringVar(value="Cloud LLM: Checking InstaBox...")
        init_caption = (
            "Voice Input: Continuous Listening — speak naturally."
            if self._listening_active
            else "Voice Input: Microphone Stopped — click 'Start Listening' to speak."
        )
        self.partial_asr_var = tk.StringVar(value=init_caption)
        default_mood = str(self.config.get("persona", "default_mood", "playful")).title()
        self.emotion_text_var = tk.StringVar(value=f"Mood: {default_mood} | Signal: Neutral")
        self.ram_text_var = tk.StringVar(value="Laptop RAM: Checking...")

        self._build_layout()
        self._update_layout_metrics()
        self.root.bind("<Configure>", self._on_root_resize)
        self._refresh_memory_list()

        fps = max(10, min(30, int(self.config.get("gui", "fps", 24))))
        self._frame_interval_ms = int(1000 / fps)
        self.root.after(self._frame_interval_ms, self._tick_avatar)
        self.root.after(40, self._poll_ipc_queue)

    def _on_root_resize(self, event: tk.Event) -> None:
        if event.widget is self.root:
            self._update_layout_metrics()

    def _update_layout_metrics(self) -> None:
        sidebar_wrap = max(180, self.left_panel.winfo_width() - 30)
        self.cloud_status_label.configure(wraplength=sidebar_wrap)
        self.speaker_status_label.configure(wraplength=sidebar_wrap)
        self.ram_label.configure(wraplength=sidebar_wrap)
        chat_wrap = max(240, self.root.winfo_width() - 430)
        self.partial_asr_label.configure(wraplength=chat_wrap)
        self.confirm_prompt_label.configure(wraplength=max(180, chat_wrap - 150))

    def _build_layout(self) -> None:
        left_frame = tk.Frame(self.root, bg="#1e293b", width=365)
        self.left_panel = left_frame
        left_frame.pack(side=tk.LEFT, fill=tk.Y)
        left_frame.pack_propagate(False)

        self.ram_label = tk.Label(
            left_frame,
            textvariable=self.ram_text_var,
            bg="#1e293b",
            fg="#64748b",
            font=("Consolas", 9),
            wraplength=335,
            justify=tk.LEFT,
            anchor=tk.W,
        )
        self.ram_label.pack(side=tk.BOTTOM, fill=tk.X, padx=12, pady=5)

        sidebar_scroll = ttk.Scrollbar(left_frame, orient=tk.VERTICAL)
        sidebar_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        sidebar_canvas = tk.Canvas(
            left_frame,
            bg="#1e293b",
            highlightthickness=0,
            yscrollcommand=sidebar_scroll.set,
        )
        sidebar_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sidebar_scroll.configure(command=sidebar_canvas.yview)
        left_content = tk.Frame(sidebar_canvas, bg="#1e293b", padx=14, pady=14)
        sidebar_window = sidebar_canvas.create_window((0, 0), window=left_content, anchor=tk.NW)
        left_content.bind(
            "<Configure>",
            lambda _event: sidebar_canvas.configure(scrollregion=sidebar_canvas.bbox("all")),
        )
        sidebar_canvas.bind(
            "<Configure>",
            lambda event: sidebar_canvas.itemconfigure(sidebar_window, width=event.width),
        )

        self.canvas = tk.Canvas(
            left_content,
            width=320,
            height=360,
            bg="#0f172a",
            highlightthickness=1,
            highlightbackground="#334155",
        )
        self.canvas.pack(pady=(0, 8))
        self._canvas_img_id = self.canvas.create_image(160, 180, anchor=tk.CENTER)
        self._canvas_notice_id = self.canvas.create_text(
            160,
            180,
            text=(
                "Place lax_avatar.gif in:\n"
                "lax/gui/assets/\n\n"
                "or provide all 7 layered PNG files."
            ),
            fill="#64748b",
            font=("Segoe UI", 9),
            justify=tk.CENTER,
            state=tk.HIDDEN if self.avatar.assets_available else tk.NORMAL,
        )

        # State Header + Graphical Voice Activity Level Meter
        self.vad_label = tk.Label(
            left_content,
            textvariable=self.state_text_var,
            bg="#0f172a",
            fg="#38bdf8",
            font=("Segoe UI", 10, "bold"),
            pady=4,
        )
        self.vad_label.pack(fill=tk.X, pady=(0, 4))

        vad_meter_frame = tk.Frame(left_content, bg="#0f172a", padx=6, pady=4)
        vad_meter_frame.pack(fill=tk.X, pady=(0, 6))

        tk.Label(
            vad_meter_frame,
            text="MIC VAD",
            bg="#0f172a",
            fg="#94a3b8",
            font=("Consolas", 8, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 6))

        self.vad_meter_canvas = tk.Canvas(
            vad_meter_frame,
            width=235,
            height=12,
            bg="#1e293b",
            highlightthickness=1,
            highlightbackground="#334155",
        )
        self.vad_meter_canvas.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._vad_bar_id = self.vad_meter_canvas.create_rectangle(0, 0, 0, 12, fill="#38bdf8", width=0)

        self.emotion_label = tk.Label(
            left_content,
            textvariable=self.emotion_text_var,
            bg="#1e293b",
            fg="#cbd5e1",
            font=("Segoe UI", 9),
        )
        self.emotion_label.pack(fill=tk.X, pady=(0, 4))

        self.cloud_status_label = tk.Label(
            left_content,
            textvariable=self.cloud_status_var,
            bg="#0f172a",
            fg="#38bdf8",
            font=("Segoe UI", 8, "bold"),
            wraplength=310,
            pady=3,
        )
        self.cloud_status_label.pack(fill=tk.X, pady=(0, 4))

        # Open-Conversation & Security Notice (Replaces fail-closed wake-word/speaker banner)
        self.speaker_status_var = tk.StringVar(
            value="Open Conversation: Any speaker | Sensitive actions require confirmation"
        )
        self.speaker_status_label = tk.Label(
            left_content,
            textvariable=self.speaker_status_var,
            bg="#0f172a",
            fg="#34d399",
            font=("Segoe UI", 8, "bold"),
            wraplength=310,
            pady=4,
        )
        self.speaker_status_label.pack(fill=tk.X, pady=(0, 6))

        # Explicit Microphone Privacy & Listening Session Controls
        self.mic_status_var = tk.StringVar(
            value="MIC: LISTENING" if self._listening_active else "MIC: STOPPED (Private)"
        )
        self.mic_status_label = tk.Label(
            left_content,
            textvariable=self.mic_status_var,
            bg="#0f172a",
            fg="#34d399" if self._listening_active else "#94a3b8",
            font=("Consolas", 8, "bold"),
            pady=3,
        )
        self.mic_status_label.pack(fill=tk.X, pady=(0, 4))

        mic_btn_row = tk.Frame(left_content, bg="#1e293b")
        mic_btn_row.pack(fill=tk.X, pady=(0, 6))
        self.toggle_listen_btn = tk.Button(
            mic_btn_row,
            text="Stop Mic" if self._listening_active else "Start Listening",
            command=self._toggle_listening_session,
            bg="#dc2626" if self._listening_active else "#16a34a",
            fg="#ffffff",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            padx=8,
            pady=5,
        )
        self.toggle_listen_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.pause_listen_btn = tk.Button(
            mic_btn_row,
            text="Pause",
            command=self._toggle_pause_listening,
            state=tk.NORMAL if self._listening_active else tk.DISABLED,
            bg="#334155",
            fg="#f8fafc",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            padx=8,
            pady=5,
        )
        self.pause_listen_btn.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Microphone & Settings Toggles
        ctrl_frame = tk.LabelFrame(
            left_content,
            text="Audio & Persona Controls",
            bg="#1e293b",
            fg="#94a3b8",
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=6,
        )
        ctrl_frame.pack(fill=tk.X, pady=(0, 6))

        tk.Checkbutton(
            ctrl_frame,
            text="Mute Microphone",
            variable=self.mic_muted_var,
            command=self._on_settings_toggled,
            bg="#1e293b",
            fg="#f8fafc",
            selectcolor="#0f172a",
            activebackground="#1e293b",
        ).pack(anchor=tk.W)

        tk.Checkbutton(
            ctrl_frame,
            text="Headphone Mode (Fast Barge-In)",
            variable=self.headphone_var,
            command=self._on_settings_toggled,
            bg="#1e293b",
            fg="#f8fafc",
            selectcolor="#0f172a",
            activebackground="#1e293b",
        ).pack(anchor=tk.W)

        tk.Checkbutton(
            ctrl_frame,
            text="Mild Playful Possessiveness",
            variable=self.possessive_var,
            command=self._on_settings_toggled,
            bg="#1e293b",
            fg="#f8fafc",
            selectcolor="#0f172a",
            activebackground="#1e293b",
        ).pack(anchor=tk.W)

        profile_row = tk.Frame(ctrl_frame, bg="#1e293b")
        profile_row.pack(fill=tk.X, pady=(4, 0))
        tk.Label(
            profile_row,
            text="Profile:",
            bg="#1e293b",
            fg="#cbd5e1",
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 6))
        profile_menu = tk.OptionMenu(
            profile_row,
            self.profile_var,
            "personal_companion",
            "professional_assistant",
            command=lambda _val: self._on_settings_toggled(),
        )
        profile_menu.configure(bg="#0f172a", fg="#f8fafc", highlightthickness=0, relief=tk.FLAT, font=("Segoe UI", 8))
        profile_menu.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Right Panel: Notebook Tabs (Conversation History & Long-Term Memory Manager)
        right_frame = tk.Frame(self.root, bg="#0f172a", padx=14, pady=14)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        notebook = ttk.Notebook(right_frame)
        notebook.pack(fill=tk.BOTH, expand=True)

        # Tab 1: Conversation History
        chat_tab = tk.Frame(notebook, bg="#0f172a")
        notebook.add(chat_tab, text="Conversation")

        chat_text_frame = tk.Frame(chat_tab, bg="#0f172a")
        chat_text_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 6))
        chat_scrollbar = ttk.Scrollbar(chat_text_frame, orient=tk.VERTICAL)
        chat_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.chat_box = tk.Text(
            chat_text_frame,
            bg="#0f172a",
            fg="#f1f5f9",
            font=("Segoe UI", 10),
            wrap=tk.WORD,
            state=tk.DISABLED,
            padx=12,
            pady=12,
            relief=tk.FLAT,
            yscrollcommand=chat_scrollbar.set,
        )
        self.chat_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        chat_scrollbar.configure(command=self.chat_box.yview)
        self.chat_box.tag_config("owner", foreground="#38bdf8", font=("Segoe UI", 10, "bold"))
        self.chat_box.tag_config("lax", foreground="#f472b6", font=("Segoe UI", 10, "bold"))
        self.chat_box.tag_config("system", foreground="#94a3b8", font=("Segoe UI", 9, "italic"))

        # Live streaming ASR partial caption bar
        self.partial_asr_label = tk.Label(
            chat_tab,
            textvariable=self.partial_asr_var,
            bg="#1e293b",
            fg="#38bdf8",
            font=("Segoe UI", 9, "italic"),
            anchor=tk.W,
            padx=10,
            pady=4,
        )
        self.partial_asr_label.pack(fill=tk.X, pady=(0, 6))

        # Non-blocking inline confirmation bar (bound strictly to pending operation_id)
        self._pending_confirm_verified: bool = False
        self._pending_confirm_op_id: str = ""
        self.confirm_frame = tk.Frame(chat_tab, bg="#451a03", padx=10, pady=8, highlightthickness=1, highlightbackground="#f59e0b")
        self.confirm_prompt_var = tk.StringVar(value="")
        self.confirm_prompt_label = tk.Label(
            self.confirm_frame,
            textvariable=self.confirm_prompt_var,
            bg="#451a03",
            fg="#fef3c7",
            font=("Segoe UI", 9, "bold"),
            wraplength=440,
            justify=tk.LEFT,
            anchor=tk.W,
        )
        self.confirm_prompt_label.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        self.confirm_send_btn = tk.Button(
            self.confirm_frame,
            text="Confirm / Send",
            command=lambda: self._respond_inline_confirm(True),
            bg="#16a34a",
            fg="#ffffff",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            padx=10,
            pady=4,
        )
        self.confirm_send_btn.pack(side=tk.LEFT, padx=(0, 4))
        tk.Button(
            self.confirm_frame,
            text="Cancel",
            command=lambda: self._respond_inline_confirm(False),
            bg="#dc2626",
            fg="#ffffff",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            padx=10,
            pady=4,
        ).pack(side=tk.LEFT)
        self._confirm_bar_visible = False

        tk.Button(
            chat_tab,
            text="Attach file to WhatsApp…",
            command=self._pick_whatsapp_attachment,
            bg="#334155",
            fg="#f8fafc",
            font=("Segoe UI", 8, "bold"),
            relief=tk.FLAT,
            padx=10,
            pady=5,
        ).pack(anchor=tk.W, pady=(0, 6))

        input_row = tk.Frame(chat_tab, bg="#0f172a")
        input_row.pack(fill=tk.X)

        self.entry = tk.Entry(
            input_row,
            bg="#1e293b",
            fg="#f8fafc",
            insertbackground="#f8fafc",
            font=("Segoe UI", 10),
            relief=tk.FLAT,
        )
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=7, padx=(0, 8))
        self.entry.bind("<Return>", lambda _e: self._send_text_message())

        tk.Button(
            input_row,
            text="Send",
            command=self._send_text_message,
            bg="#ec4899",
            fg="#ffffff",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=16,
            pady=6,
        ).pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            input_row,
            text="Interrupt (Barge-In)",
            command=self._trigger_manual_barge_in,
            bg="#334155",
            fg="#f8fafc",
            font=("Segoe UI", 9),
            relief=tk.FLAT,
            padx=12,
            pady=6,
        ).pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            input_row,
            text="Emergency Stop",
            command=self._trigger_emergency_stop,
            bg="#dc2626",
            fg="#ffffff",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=12,
            pady=6,
        ).pack(side=tk.LEFT)

        # Tab 2: Long-Term Memory Controls (Correct / Delete / Add)
        mem_tab = tk.Frame(notebook, bg="#0f172a", padx=10, pady=10)
        notebook.add(mem_tab, text="Memories")
        mem_tab.grid_rowconfigure(0, weight=1)
        mem_tab.grid_columnconfigure(0, weight=1)

        mem_list_frame = tk.Frame(mem_tab, bg="#0f172a")
        mem_list_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 4))
        mem_y_scrollbar = ttk.Scrollbar(mem_list_frame, orient=tk.VERTICAL)
        mem_y_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        mem_x_scrollbar = ttk.Scrollbar(mem_tab, orient=tk.HORIZONTAL)
        self.mem_listbox = tk.Listbox(
            mem_list_frame,
            bg="#1e293b",
            fg="#f1f5f9",
            selectbackground="#3b82f6",
            font=("Segoe UI", 10),
            relief=tk.FLAT,
            xscrollcommand=mem_x_scrollbar.set,
            yscrollcommand=mem_y_scrollbar.set,
        )
        self.mem_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        mem_y_scrollbar.configure(command=self.mem_listbox.yview)
        mem_x_scrollbar.configure(command=self.mem_listbox.xview)
        mem_x_scrollbar.grid(row=1, column=0, sticky="ew")
        self._displayed_memory_ids: list[int] = []

        mem_btn_row = tk.Frame(mem_tab, bg="#0f172a")
        mem_btn_row.grid(row=2, column=0, sticky="ew", pady=(6, 0))

        tk.Button(
            mem_btn_row,
            text="Add Memory",
            command=self._add_memory_dialog,
            bg="#2563eb",
            fg="#ffffff",
            relief=tk.FLAT,
            padx=12,
            pady=5,
        ).pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            mem_btn_row,
            text="Edit / Correct Selected",
            command=self._edit_selected_memory,
            bg="#334155",
            fg="#ffffff",
            relief=tk.FLAT,
            padx=12,
            pady=5,
        ).pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            mem_btn_row,
            text="Forget Selected",
            command=self._delete_selected_memory,
            bg="#dc2626",
            fg="#ffffff",
            relief=tk.FLAT,
            padx=12,
            pady=5,
        ).pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            mem_btn_row,
            text="Refresh",
            command=self._refresh_memory_list,
            bg="#334155",
            fg="#ffffff",
            relief=tk.FLAT,
            padx=12,
            pady=5,
        ).pack(side=tk.RIGHT)

    def _update_vad_meter(self, rms: float, speech_active: bool) -> None:
        """Render real-time microphone RMS bar and speech activity color in the Voice Activity Indicator."""
        scaled = min(1.0, max(0.0, rms * 8.0))
        bar_width = int(round(scaled * 235))
        bar_color = "#34d399" if speech_active else "#38bdf8"
        self.vad_meter_canvas.coords(self._vad_bar_id, 0, 0, bar_width, 12)
        self.vad_meter_canvas.itemconfig(self._vad_bar_id, fill=bar_color)

    def _append_chat(self, speaker: str, text: str, tag: str) -> None:
        self.chat_box.configure(state=tk.NORMAL)
        self.chat_box.insert(tk.END, f"{speaker}: ", tag)
        self.chat_box.insert(tk.END, f"{text}\n\n")
        self.chat_box.see(tk.END)
        self.chat_box.configure(state=tk.DISABLED)

    def _update_ram_status(self, payload: dict[str, object]) -> None:
        total = float(payload.get("system_total_mb", 0.0) or 0.0)
        used = float(payload.get("system_used_mb", 0.0) or 0.0)
        available = float(payload.get("avail_mb", 0.0) or 0.0)
        is_critical = bool(payload.get("is_critical", False))
        is_warning = bool(payload.get("is_warning", False))
        if total <= 0:
            self.ram_text_var.set("Laptop RAM: telemetry unavailable")
            self.ram_label.configure(fg="#64748b")
            return

        status = "CRITICAL" if is_critical else "LOW" if is_warning else "OK"
        self.ram_text_var.set(
            f"Laptop RAM {status}: {used / 1024:.1f}/{total / 1024:.1f} GB used"
            f" | {available / 1024:.1f} GB available"
        )
        color = "#ef4444" if is_critical else "#fbbf24" if is_warning else "#34d399"
        self.ram_label.configure(fg=color)

    def _send_text_message(self) -> None:
        text = self.entry.get().strip()
        if not text:
            return
        self.entry.delete(0, tk.END)
        self._append_chat(self.owner_label, text, "owner")
        self.bus.safe_put(
            self.bus.brain_queue,
            IpcMessage(
                event=EventType.USER_TEXT_INPUT,
                source="gui",
                payload={"text": text, "speaker_verified": False, "input_source": "gui_keyboard"},
            ),
        )

    def _pick_whatsapp_attachment(self) -> None:
        path = filedialog.askopenfilename(parent=self.root, title="Choose a WhatsApp attachment")
        if not path:
            return
        recipient = simpledialog.askstring(
            "WhatsApp recipient",
            "Enter the exact contact or group name:",
            parent=self.root,
        )
        if not recipient or not recipient.strip():
            return
        caption = simpledialog.askstring(
            "WhatsApp caption",
            "Optional caption (leave blank for no caption):",
            parent=self.root,
        )
        if caption is None:
            return
        self.bus.safe_put(
            self.bus.brain_queue,
            IpcMessage(
                event=EventType.WHATSAPP_LOCAL_ATTACHMENT,
                source="gui",
                payload={
                    "path": path,
                    "recipient": recipient.strip(),
                    "caption": caption.strip(),
                },
            ),
        )

    def _trigger_manual_barge_in(self) -> None:
        msg = IpcMessage(event=EventType.BARGE_IN_TRIGGERED, source="gui")
        self.bus.safe_put(self.bus.audio_queue, msg)
        self.bus.safe_put(self.bus.speech_queue, msg)
        self.bus.safe_put(self.bus.brain_queue, msg)

    def _show_inline_confirm(self, prompt_str: str, orig_verified: bool, operation_id: str = "") -> None:
        self._pending_confirm_verified = orig_verified
        self._pending_confirm_op_id = operation_id
        self.confirm_prompt_var.set(prompt_str)
        self.confirm_send_btn.configure(state=tk.NORMAL)
        if not self._confirm_bar_visible:
            self.confirm_frame.pack(fill=tk.X, pady=(0, 6), before=self.entry.master)
            self._confirm_bar_visible = True

    def _hide_inline_confirm(self) -> None:
        self._pending_confirm_op_id = ""
        if self._confirm_bar_visible:
            self.confirm_frame.pack_forget()
            self._confirm_bar_visible = False

    def _respond_inline_confirm(self, approved: bool) -> None:
        if approved and not self._confirm_bar_visible:
            return
        self.confirm_send_btn.configure(state=tk.DISABLED)
        reply_word = "yes confirm" if approved else "no cancel"
        orig_verified = self._pending_confirm_verified
        op_id = self._pending_confirm_op_id
        self._hide_inline_confirm()
        self.bus.safe_put(
            self.bus.brain_queue,
            IpcMessage(
                event=EventType.USER_TEXT_INPUT,
                source="gui",
                payload={
                    "text": reply_word,
                    "speaker_verified": orig_verified,
                    "input_source": "gui_confirm_bar",
                    "operation_id": op_id,
                },
            ),
        )

    def _trigger_emergency_stop(self) -> None:
        """Immediate emergency stop cancelling any running multi-step agent plan, confirmation, or speech."""
        self._hide_inline_confirm()
        msg = IpcMessage(event=EventType.AGENT_EMERGENCY_STOP, source="gui")
        self.bus.safe_put(self.bus.audio_queue, IpcMessage(event=EventType.BARGE_IN_TRIGGERED, source="gui"))
        self.bus.safe_put(self.bus.speech_queue, IpcMessage(event=EventType.BARGE_IN_TRIGGERED, source="gui"))
        self.bus.safe_put(self.bus.brain_queue, msg)
        self._append_chat("System", "Emergency Stop activated — cancelled active agent tasks and speech.", "system")

    def _send_listening_control(self, action: str) -> None:
        msg = IpcMessage(event=EventType.LISTENING_CONTROL, source="gui", payload={"action": action})
        self.bus.safe_put(self.bus.audio_queue, msg)
        self.bus.safe_put(self.bus.brain_queue, msg)

    def _toggle_listening_session(self) -> None:
        if self._listening_active:
            self._listening_active = False
            self._listening_paused = False
            self.toggle_listen_btn.configure(text="Start Listening", bg="#16a34a")
            self.pause_listen_btn.configure(text="Pause", state=tk.DISABLED)
            self._send_listening_control("stop")
        else:
            self._listening_active = True
            self._listening_paused = False
            self.toggle_listen_btn.configure(text="Stop Mic", bg="#dc2626")
            self.pause_listen_btn.configure(text="Pause", state=tk.NORMAL)
            self._send_listening_control("start")

    def _toggle_pause_listening(self) -> None:
        if not self._listening_active:
            return
        if self._listening_paused:
            self._listening_paused = False
            self.pause_listen_btn.configure(text="Pause")
            self._send_listening_control("resume")
        else:
            self._listening_paused = True
            self.pause_listen_btn.configure(text="Resume")
            self._send_listening_control("pause")

    def _on_settings_toggled(self) -> None:
        payload = {
            "mic_muted": bool(self.mic_muted_var.get()),
            "headphone_mode": bool(self.headphone_var.get()),
            "barge_in_enabled": bool(self.headphone_var.get()),
            "mild_possessiveness": bool(self.possessive_var.get()),
            "persona_profile": str(self.profile_var.get()),
        }
        for q in (self.bus.audio_queue, self.bus.brain_queue):
            self.bus.safe_put(q, IpcMessage(event=EventType.SETTINGS_UPDATED, source="gui", payload=payload))

    def _refresh_memory_list(self) -> None:
        self.mem_listbox.delete(0, tk.END)
        self._displayed_memory_ids.clear()
        records = self.memory_db.list_all_memories(limit=100)
        for rec in records:
            self._displayed_memory_ids.append(rec.id)
            self.mem_listbox.insert(tk.END, f"#{rec.id} [{rec.category}] (imp={rec.importance:.2f}) — {rec.content}")

    def _add_memory_dialog(self) -> None:
        content = simpledialog.askstring("Add Memory", "Enter a fact or preference for LAX to remember:", parent=self.root)
        if content and content.strip():
            from lax.memory.retrieval import MemoryRetriever

            emb = MemoryRetriever(self.config, self.memory_db).encode_for_storage(content.strip())
            self.memory_db.add_memory(content.strip(), category="manual", importance=0.85, embedding_blob=emb)
            self._refresh_memory_list()

    def _edit_selected_memory(self) -> None:
        sel = self.mem_listbox.curselection()
        if not sel:
            return
        idx = int(sel[0])
        mem_id = self._displayed_memory_ids[idx]
        current_text = self.mem_listbox.get(idx).split(" — ", 1)[-1]
        updated = simpledialog.askstring("Correct Memory", "Edit memory content:", initialvalue=current_text, parent=self.root)
        if updated and updated.strip():
            from lax.memory.retrieval import MemoryRetriever

            emb = MemoryRetriever(self.config, self.memory_db).encode_for_storage(updated.strip())
            self.memory_db.update_memory_content(mem_id, updated.strip(), embedding_blob=emb)
            self._refresh_memory_list()

    def _delete_selected_memory(self) -> None:
        sel = self.mem_listbox.curselection()
        if not sel:
            return
        idx = int(sel[0])
        mem_id = self._displayed_memory_ids[idx]
        self.memory_db.delete_memory_by_id(mem_id)
        self._refresh_memory_list()

    def _tick_avatar(self) -> None:
        photo, y_offset = self.avatar.get_current_frame()
        if photo is not None:
            self.canvas.itemconfig(self._canvas_notice_id, state=tk.HIDDEN)
            self.canvas.itemconfig(self._canvas_img_id, image=photo)
            self.canvas.coords(self._canvas_img_id, 160, 180 + y_offset)
        else:
            self.canvas.itemconfig(self._canvas_notice_id, state=tk.NORMAL)
        self.root.after(self._frame_interval_ms, self._tick_avatar)

    def _poll_ipc_queue(self) -> None:
        while True:
            msg = self.bus.safe_get(self.bus.gui_queue, timeout=0.0)
            if msg is None:
                break

            if msg.event == EventType.STATE_CHANGE:
                st = str(msg.payload.get("state", "IDLE"))
                self.state_text_var.set(f"STATE: {st}")
                if st == "IDLE":
                    self.avatar.reset_expression()
                    self.partial_asr_var.set("Voice Input: Microphone Stopped — click 'Start Listening' to speak.")
                elif st == "PAUSED":
                    self.avatar.reset_expression()
                    self.partial_asr_var.set("Voice Input: Listening Paused.")
                elif st == "LISTENING":
                    self.partial_asr_var.set("Voice Input: Continuous Listening — speak naturally...")
                elif st == "THINKING":
                    self.avatar.set_expression("thinking")
            elif msg.event == EventType.MIC_STATUS:
                m_st = str(msg.payload.get("status", "stopped")).lower()
                m_msg = str(msg.payload.get("message", "")).strip()
                status_map = {
                    "listening": ("MIC: LISTENING (Local Only)", "#34d399"),
                    "paused": ("MIC: PAUSED", "#fbbf24"),
                    "muted": ("MIC: MUTED", "#fbbf24"),
                    "echo_guard": ("MIC: PAUSED (Speaking — Echo Guard)", "#38bdf8"),
                    "stopped": ("MIC: STOPPED (Private)", "#94a3b8"),
                    "reconnecting": ("MIC: RECONNECTING...", "#fbbf24"),
                    "disconnected": ("MIC: DISCONNECTED", "#f87171"),
                    "error": ("MIC: ERROR", "#f87171"),
                }
                label, color = status_map.get(m_st, (f"MIC: {m_st.upper()}", "#94a3b8"))
                self.mic_status_var.set(label if not m_msg else f"{label} — {m_msg}")
                self.mic_status_label.configure(fg=color)
            elif msg.event == EventType.MIC_LEVEL:
                rms = float(msg.payload.get("rms", 0.0))
                active = bool(msg.payload.get("speech_active", False))
                self._update_vad_meter(rms, active)
            elif msg.event == EventType.SPEAKER_REJECTED:
                reason = str(msg.payload.get("reason", "Unverified speaker for sensitive action"))
                self.speaker_status_var.set(f"Action Confirmation Required: {reason}")
                self.speaker_status_label.configure(fg="#fbbf24")
            elif msg.event == EventType.ASR_PARTIAL_TEXT:
                partial = str(msg.payload.get("text", "")).strip()
                if partial:
                    self.partial_asr_var.set(f"Listening: {partial} ...")
            elif msg.event == EventType.ASR_FINAL_TEXT:
                final_txt = str(msg.payload.get("text", ""))
                self.partial_asr_var.set(f"Recognized: {final_txt}")
                self._append_chat(f"{self.owner_label} (Voice)", final_txt, "owner")
            elif msg.event == EventType.AGENT_PROGRESS:
                status_txt = str(msg.payload.get("status", ""))
                if status_txt:
                    self.partial_asr_var.set(f"Agent: {status_txt}")
                    self._append_chat("Agent Progress", status_txt, "system")
            elif msg.event == EventType.LLM_SENTENCE_READY:
                self._append_chat("LAX", str(msg.payload.get("sentence", "")), "lax")
            elif msg.event == EventType.AVATAR_EXPRESSION:
                expr = str(msg.payload.get("expression", "happy"))
                mood = str(msg.payload.get("mood", "playful"))
                emo = str(msg.payload.get("nuance") or msg.payload.get("emotion", "neutral"))
                sit = str(msg.payload.get("situation", "casual"))
                self.avatar.set_expression(expr)
                self.emotion_text_var.set(
                    f"Mood: {mood.title()} ({sit.title()}) | {self.owner_label} Signal: {emo.title()}"
                )
            elif msg.event == EventType.PLAYBACK_LOUDNESS:
                self.avatar.audio_rms = float(msg.payload.get("rms", 0.0))
            elif msg.event == EventType.MEMORY_UPDATED:
                self._refresh_memory_list()
            elif msg.event == EventType.LLM_CONNECTION_STATUS:
                cloud_ok = bool(msg.payload.get("cloud_healthy", False))
                p_mode = str(msg.payload.get("provider_mode", "cloud"))
                local_run = bool(msg.payload.get("local_running", False))
                if cloud_ok:
                    self.cloud_status_var.set("Cloud LLM: Online (InstaBox Qwen2.5-3B)")
                    self.cloud_status_label.configure(fg="#34d399")
                elif local_run:
                    self.cloud_status_var.set(f"Cloud LLM: Offline | Local Qwen 0.5B Active ({p_mode})")
                    self.cloud_status_label.configure(fg="#fbbf24")
                else:
                    self.cloud_status_var.set("Cloud LLM: Offline (Local Voice & Tools Active)")
                    self.cloud_status_label.configure(fg="#f87171")
            elif msg.event == EventType.RAM_WARNING:
                self._update_ram_status(msg.payload)
            elif msg.event == EventType.AUTOMATION_CONFIRM_REQUEST:
                prompt_str = str(msg.payload.get("prompt", "Confirm risky action?"))
                orig_verified = bool(msg.payload.get("speaker_verified", False))
                op_id = str(msg.payload.get("operation_id", ""))
                self._show_inline_confirm(prompt_str, orig_verified, operation_id=op_id)
            elif msg.event == EventType.AUTOMATION_CONFIRM_CLEAR:
                self._hide_inline_confirm()

        if not self.bus.shutdown_event.is_set():
            self.root.after(40, self._poll_ipc_queue)
        else:
            self.root.quit()

    def _on_close(self) -> None:
        self.bus.shutdown_event.set()
        self.root.quit()

    def run(self) -> None:
        """Start Tkinter mainloop."""
        self.root.mainloop()
