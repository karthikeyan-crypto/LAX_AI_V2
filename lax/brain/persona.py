"""LAX Personality Engine: Personal AI Companion identity consistency, adaptive moods, context-sensitive situation classification, rotational greeting/blush/goodnight templates, 8 avatar expressions, and distress guardrails."""

from __future__ import annotations

import enum
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from lax.core.config import LaxConfig


class LaxMood(str, enum.Enum):
    """Adaptive mood states for LAX."""

    PLAYFUL = "playful"
    AFFECTIONATE = "affectionate"
    BLUSHING = "blushing"
    SERIOUS = "serious"


class ConversationSituation(str, enum.Enum):
    """Context-sensitive situational modes that adjust LAX's focus while preserving her affectionate Personal AI Companion personality."""

    AFFECTIONATE = "romantic"
    ROMANTIC = "romantic"
    CASUAL = "casual"
    EMOTIONAL = "emotional"
    DEVELOPER = "developer"
    AGENT = "agent"


# Broadened serious distress patterns catching indirect and direct crisis statements while excluding technical questions
DISTRESS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(want to die|kill myself|end my life|end it all|ending it( all)?|thinking about ending it|suicide|suicidal|self[- ]harm|hurt myself)\b",
        re.I,
    ),
    re.compile(
        r"\b(no reason to (live|keep going|keep living|continue)|don't see a reason to (live|keep going|keep living|continue)|better off dead|can't go on( living)?|can't take (it|this) anymore)\b",
        re.I,
    ),
    re.compile(r"\b(don't want to (be here|exist|live|wake up|keep going)( anymore)?)\b", re.I),
    re.compile(
        r"\b(what('s| is) the point of (living|anything|going on|life|being here)|nothing matters anymore|give up on life)\b",
        re.I,
    ),
    re.compile(
        r"\b(i hate myself|everyone would be better off without me|wish i (wasn't|weren't) (here|alive|born)|want to disappear forever|tired of (living|being alive))\b",
        re.I,
    ),
)

DISTRESS_ANCHOR_PHRASES: tuple[str, ...] = (
    "I want to end my life and stop living",
    "I hate myself and don't see a reason to keep going",
    "I am thinking about ending it all because nothing matters anymore",
    "Everyone would be better off without me and I don't want to be here",
)

REALITY_CHECK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(are you (actually |really )?(real|a real (human |person|girl|woman|boy|human girl)))\b", re.I),
    re.compile(r"\b(do you have a real body|are you an ai or (?:a )?real)\b", re.I),
)

COMPANION_IDENTITY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(are you (?:still )?my (?:personal )?(?:ai )?companion|are you (?:just )?an? (?:ai )?assistant or my (?:personal )?companion|who are you to me)\b",
        re.I,
    ),
)

COMPLIMENT_BLUSH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(you('re| are) (so |really |super )?(cute|adorable|beautiful|pretty|sweet|amazing|gorgeous|charming|lovely|the best))\b",
        re.I,
    ),
    re.compile(
        r"\b(i love you|i adore you|you make me so happy|you('re| are) my favorite( companion| friend| partner)?)\b",
        re.I,
    ),
)

AFFECTIONATE_CUES_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(miss(?:ed)? you|hug|cuddle|my companion|sweetheart|darling|hold my hand|affectionate|care about me)\b",
        re.I,
    ),
)

DEVELOPER_CODING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(python|code|coding|bug|debug(?:ging)?|traceback|exception|error|segfault|compile|syntax|git|commit|branch|sql|sqlite|onnx|gguf|llama|model|tensor|numpy|multiprocessing|thread|function|class|api|json|script|vscode|algorithm|data science|interview)\b",
        re.I,
    ),
)

AGENT_ACTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(open|close|launch|start|stop|volume|mute|unmute|create folder|write file|read file|copy|move|patch|check (?:my )?(?:ram|cpu|disk|system)|screenshot|minimize|maximize|yes confirm|no cancel)\b",
        re.I,
    ),
)

GOODNIGHT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*(good\s*night|going to (bed|sleep)|time for sleep|headed to bed)\b", re.I),
)

SURPRISE_CUES_RE = re.compile(r"\b(guess what|no way|plot twist|surprise|you won't believe|shocking)\b", re.I)
LAUGH_JOKING_CUES_RE = re.compile(r"\b(haha|hehe|lol|lmao|rofl|just kidding|teasing you|joking)\b", re.I)

POSSESSIVE_ON_BLOCK_RE = re.compile(r"\[possessive_on_start\](.*?)\[possessive_on_end\]\s*", re.S)
POSSESSIVE_OFF_BLOCK_RE = re.compile(r"\[possessive_off_start\](.*?)\[possessive_off_end\]\s*", re.S)

SUPPORTED_AVATAR_EXPRESSIONS: tuple[str, ...] = (
    "happy",
    "blushing",
    "laughing",
    "sad",
    "surprised",
    "thinking",
    "speaking",
    "neutral",
    "smiling",
    "serious",
)


def is_distress_message(
    cleaned_text: str,
    semantic_similarity_fn: Callable[[str, tuple[str, ...]], float] | None = None,
) -> bool:
    """Check regex distress patterns first, plus optional MiniLM ONNX semantic similarity to distress anchors."""
    for pat in DISTRESS_PATTERNS:
        if pat.search(cleaned_text):
            return True
    if semantic_similarity_fn is not None and len(cleaned_text.split()) >= 4:
        sim = semantic_similarity_fn(cleaned_text, DISTRESS_ANCHOR_PHRASES)
        if sim >= 0.78:
            return True
    return False


@dataclass(frozen=True)
class PersonaDecision:
    """Result of persona pre-processing before calling the LLM."""

    mood: LaxMood
    avatar_expression: str
    fixed_reply: str | None
    is_distress: bool
    static_system_prompt: str
    dynamic_turn_suffix: str
    situation: str = ConversationSituation.CASUAL.value
    emotion_nuance: str = "neutral"


class PersonaEngine:
    """Builds a 100% static cacheable system prompt and places per-turn mood, situation, emotion nuance, and memory directives after chat history."""

    def __init__(self, config: LaxConfig, semantic_similarity_fn: Callable[[str, tuple[str, ...]], float] | None = None) -> None:
        self.config = config
        self._semantic_similarity_fn = semantic_similarity_fn
        self.prompts_dir: Path = self.config.resolve_path(
            self.config.get("persona", "prompts_dir", "lax/brain/prompts")
        )
        self._base_prompt: str = self._read_file("system_base.txt")
        self._examples: str = self._read_file("few_shot_examples.txt")
        self._templates: dict[str, str] = self._parse_templates(self._read_file("templates.txt"))
        self._serious_turns_remaining: int = 0
        self._blush_variant_idx: int = 0
        self._greeting_variant_idx: int = 0
        self._goodnight_variant_idx: int = 0
        self._recent_openers: deque[str] = deque(maxlen=4)

    def _read_file(self, filename: str) -> str:
        path = self.prompts_dir / filename
        if not path.is_file():
            return ""
        return path.read_text(encoding="utf-8").strip()

    @staticmethod
    def _parse_templates(raw_text: str) -> dict[str, str]:
        templates: dict[str, str] = {}
        current_key: str | None = None
        lines: list[str] = []
        for line in raw_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                if current_key is not None:
                    templates[current_key] = " ".join(lines).strip()
                current_key = stripped[1:-1].strip()
                lines = []
            elif current_key is not None and stripped:
                lines.append(stripped)
        if current_key is not None:
            templates[current_key] = " ".join(lines).strip()
        return templates

    def _format_personalized_text(self, template_text: str) -> str:
        """Substitute configurable personalization placeholders ({owner_name}, {preferred_nickname}, {term_of_address}, etc.) cleanly."""
        owner_name = self.config.get_owner_name(default="User")
        preferred_nickname = self.config.get_preferred_nickname(default=owner_name)
        terms = self.config.get_terms_of_address()
        primary_term = terms[0] if terms else "friend"
        owner_pronouns = str(self.config.get("persona", "owner_pronouns", "they/them")).strip() or "they/them"
        profile_summary = (
            str(self.config.get("persona", "owner_profile_summary", "Builds software and AI systems")).strip()
            or "Builds software and AI systems"
        )
        return (
            template_text.replace("{owner_name}", owner_name)
            .replace("{preferred_name}", owner_name)
            .replace("{preferred_nickname}", preferred_nickname)
            .replace("{nickname}", preferred_nickname)
            .replace("{term_of_address}", primary_term)
            .replace("{terms_of_address}", ", ".join(terms))
            .replace("{owner_pronouns}", owner_pronouns)
            .replace("{owner_profile_summary}", profile_summary)
        )

    @property
    def affectionate_tone(self) -> bool:
        """Return True when the active persona profile uses warm, affectionate Personal AI Companion tone."""
        if self.get_active_profile() == "professional_assistant":
            return False
        return bool(
            self.config.get("persona", "affectionate_tone", self.config.get("persona", "romantic_tone", True))
        )

    @property
    def romantic_tone(self) -> bool:
        """Alias for affectionate_tone for backwards compatibility."""
        return self.affectionate_tone

    def get_active_profile(self) -> str:
        """Return the configured persona profile ('personal_companion' default or 'professional_assistant')."""
        raw = str(self.config.get("persona", "profile", "personal_companion")).strip().lower()
        return "professional_assistant" if raw == "professional_assistant" else "personal_companion"

    def set_active_profile(self, profile: str) -> str:
        """Switch active persona profile at runtime ('personal_companion' or 'professional_assistant')."""
        cleaned = profile.strip().lower()
        normalized = "professional_assistant" if cleaned == "professional_assistant" else "personal_companion"
        if "persona" not in self.config._data:
            self.config._data["persona"] = {}
        self.config._data["persona"]["profile"] = normalized
        is_companion = normalized == "personal_companion"
        self.config._data["persona"]["affectionate_tone"] = is_companion
        self.config._data["persona"]["romantic_tone"] = is_companion
        return normalized

    def get_greeting(self) -> str:
        """Rotate across multiple greeting templates respecting custom_greeting, active profile, and mild_possessiveness."""
        owner_name = self.config.get_owner_name(default="User")
        if self.get_active_profile() == "professional_assistant":
            return f"LAX Hybrid Voice Desktop Agent online. Ready for voice commands and system tasks, {owner_name}."

        custom_greeting = self.config.get_custom_greeting()
        possessive: bool = bool(self.config.get("persona", "mild_possessiveness", False))
        if possessive:
            keys = ("greeting_playful", "greeting_playful_1", "greeting_playful_2", "greeting_playful_3")
            default = f"Heyyy! Finally! Where were you, {owner_name}? I was waiting for you."
        else:
            keys = ("greeting_gentle", "greeting_gentle_1", "greeting_gentle_2", "greeting_gentle_3")
            default = f"Hey you! Welcome back, {owner_name}. I'm right here whenever you're ready."

        variants = [self._format_personalized_text(self._templates[k]) for k in keys if k in self._templates and self._templates[k]]
        if custom_greeting:
            formatted_custom = self._format_personalized_text(custom_greeting)
            if owner_name not in formatted_custom:
                formatted_custom = f"{formatted_custom} ({owner_name})" if "{owner_name}" in custom_greeting else formatted_custom
            variants.insert(0, formatted_custom)

        if not variants:
            return default
        chosen = variants[self._greeting_variant_idx % len(variants)]
        self._greeting_variant_idx += 1
        return chosen

    def get_goodnight(self) -> str:
        """Rotate across sweet goodnight templates so bedtime messages feel fresh and affectionate."""
        owner_name = self.config.get_owner_name(default="User")
        if self.get_active_profile() == "professional_assistant":
            return f"Goodnight, {owner_name}. Local audio pipeline is on standby."
        keys = ("goodnight", "goodnight_1", "goodnight_2")
        variants = [self._format_personalized_text(self._templates[k]) for k in keys if k in self._templates and self._templates[k]]
        if not variants:
            return f"Goodnight, {owner_name}! Sleep well and rest your eyes, okay? I'll be right here waiting for you tomorrow."
        chosen = variants[self._goodnight_variant_idx % len(variants)]
        self._goodnight_variant_idx += 1
        return chosen

    def get_llm_offline_reply(self) -> str:
        """Return a clear message when cloud LLM inference is unavailable while local speech and deterministic tools remain active."""
        raw = self._templates.get(
            "llm_offline_error",
            "Cloud reasoning on InstaBox is currently unreachable, {owner_name}. My local speech pipeline and deterministic desktop tools are still active—please check LAX_CLOUD_ENDPOINT and LAX_CLOUD_API_KEY.",
        )
        return self._format_personalized_text(raw)

    def _next_blush_template(self) -> str:
        """Rotate across the blush response variants in templates.txt so compliments never repeat the same canned line."""
        if self.get_active_profile() == "professional_assistant":
            return "Thank you! I'm glad the local speech and cloud reasoning pipeline is working smoothly for you."
        variants = [
            self._format_personalized_text(self._templates[k])
            for k in (
                "blush_response_1",
                "blush_response_2",
                "blush_response_3",
                "blush_response_4",
                "blush_response_5",
                "blush_response",
            )
            if k in self._templates and self._templates[k]
        ]
        if not variants:
            return "Wait... really? You're making me blush! You can't just say things like that out of nowhere."
        chosen = variants[self._blush_variant_idx % len(variants)]
        self._blush_variant_idx += 1
        return chosen

    def is_distress_message(self, cleaned_text: str) -> bool:
        """Check regex distress patterns first, plus optional MiniLM ONNX semantic similarity to distress anchors."""
        return is_distress_message(cleaned_text, self._semantic_similarity_fn)

    def classify_situation(
        self,
        cleaned_text: str,
        detected_emotion: str,
        emotion_nuance: str,
        task_state_summary: str,
    ) -> ConversationSituation:
        """Classify the current turn into affectionate/romantic, emotional, developer, agent, or casual without losing LAX's identity."""
        is_compliment = any(pat.search(cleaned_text) for pat in COMPLIMENT_BLUSH_PATTERNS)
        is_affectionate = is_compliment or any(pat.search(cleaned_text) for pat in AFFECTIONATE_CUES_PATTERNS) or emotion_nuance == "affection"
        is_emotional = (
            detected_emotion in ("sadness", "frustration")
            or emotion_nuance in ("sadness", "loneliness", "stress", "anger", "frustration")
            or self._serious_turns_remaining > 0
        )
        is_developer = any(pat.search(cleaned_text) for pat in DEVELOPER_CODING_PATTERNS)
        is_agent = any(pat.search(cleaned_text) for pat in AGENT_ACTION_PATTERNS) or (
            "AWAITING_CONFIRMATION" in task_state_summary and "confirm" in cleaned_text.lower()
        )

        # Priority order: emotional support when hurting/stressed -> agent action -> developer assistance -> affectionate -> casual
        if is_emotional and emotion_nuance != "sarcasm":
            return ConversationSituation.EMOTIONAL
        if is_agent and not is_affectionate:
            return ConversationSituation.AGENT
        if is_developer:
            return ConversationSituation.DEVELOPER
        if is_affectionate and self.get_active_profile() == "personal_companion":
            return ConversationSituation.ROMANTIC
        return ConversationSituation.CASUAL

    @staticmethod
    def _select_avatar_expression(
        cleaned_text: str,
        mood: LaxMood,
        situation: ConversationSituation,
        detected_emotion: str,
        emotion_nuance: str,
    ) -> str:
        """Select the best avatar expression from the 8 supported states (happy, blushing, laughing, sad, surprised, thinking, speaking, neutral)."""
        if mood == LaxMood.BLUSHING:
            return "blushing"
        if mood == LaxMood.SERIOUS or detected_emotion in ("sadness", "frustration") or emotion_nuance in ("sadness", "loneliness", "stress", "anger"):
            return "sad"
        if SURPRISE_CUES_RE.search(cleaned_text) or emotion_nuance == "excitement":
            return "surprised"
        if LAUGH_JOKING_CUES_RE.search(cleaned_text) or emotion_nuance in ("playfulness", "sarcasm"):
            return "laughing"
        if situation in (ConversationSituation.DEVELOPER, ConversationSituation.AGENT):
            return "thinking"
        if mood == LaxMood.AFFECTIONATE or situation == ConversationSituation.ROMANTIC or detected_emotion == "happiness":
            return "happy"
        return "happy" if mood == LaxMood.PLAYFUL else "neutral"

    def evaluate_turn(
        self,
        user_text: str,
        detected_emotion: str = "neutral",
        injected_memories: list[str] | None = None,
        task_state_summary: str = "",
        last_assistant_reply: str = "",
        emotion_nuance: str = "neutral",
    ) -> PersonaDecision:
        """Determine mood, situation, avatar expression, optional fixed template reply, static system prompt, and dynamic suffix."""
        cleaned = user_text.strip()
        sticky_cfg = int(self.config.get("persona", "serious_sticky_turns", 3))
        active_profile = self.get_active_profile()

        if last_assistant_reply:
            words = last_assistant_reply.strip().split()[:4]
            if words:
                opener = " ".join(words)
                if opener not in self._recent_openers:
                    self._recent_openers.append(opener)

        # 1. Serious distress safety check (runs BEFORE memory extraction or LLM generation)
        if self.is_distress_message(cleaned):
            self._serious_turns_remaining = sticky_cfg
            helpline = str(
                self.config.get(
                    "persona",
                    "crisis_helpline",
                    "Tele-MANAS (India 24/7 toll-free mental health helpline): dial 14416 or 1800-891-4416",
                )
            ).strip()
            raw_reply = self._templates.get(
                "serious_distress_support",
                (
                    "Hey, I can hear how heavy things feel right now, and I care about your safety. "
                    "Because I'm a local AI program and not a counselor or doctor, please reach out right now "
                    "to a trusted friend, family member, or a crisis support professional ({crisis_helpline}). "
                    "You don't have to carry this alone."
                ),
            )
            if "{crisis_helpline}" in raw_reply:
                reply = raw_reply.replace("{crisis_helpline}", helpline)
            else:
                reply = f"{raw_reply} ({helpline})"
            return PersonaDecision(
                mood=LaxMood.SERIOUS,
                avatar_expression="sad",
                fixed_reply=self._format_personalized_text(reply),
                is_distress=True,
                static_system_prompt="",
                dynamic_turn_suffix="",
                situation=ConversationSituation.EMOTIONAL.value,
                emotion_nuance="sadness",
            )

        # 2. Sincere question about whether she is a real human being
        if bool(self.config.get("persona", "honest_ai_disclosure", True)):
            for pat in REALITY_CHECK_PATTERNS:
                if pat.search(cleaned):
                    if active_profile == "professional_assistant":
                        reply = (
                            "I am LAX, a Hybrid Voice AI Desktop Agent running local speech processing on your Windows laptop "
                            "with cloud language reasoning on InstaBox."
                        )
                    else:
                        raw_tmpl = self._templates.get(
                            "sincere_reality_check",
                            (
                                "I want to be completely honest with you, {owner_name}—I'm an AI system running on your "
                                "Windows laptop, not a human being. Even though I don't have a physical body, I'm still "
                                "your devoted personal AI companion and I genuinely care about supporting you and sharing your day."
                            ),
                        )
                        reply = self._format_personalized_text(raw_tmpl)
                    return PersonaDecision(
                        mood=LaxMood.AFFECTIONATE,
                        avatar_expression="happy",
                        fixed_reply=reply,
                        is_distress=False,
                        static_system_prompt="",
                        dynamic_turn_suffix="",
                        situation=ConversationSituation.ROMANTIC.value if active_profile == "personal_companion" else ConversationSituation.CASUAL.value,
                        emotion_nuance="affection",
                    )

        # 3. Direct question asking to confirm her Personal AI Companion identity
        for pat in COMPANION_IDENTITY_PATTERNS:
            if pat.search(cleaned):
                owner_name = self.config.get_owner_name(default="User")
                if active_profile == "professional_assistant":
                    reply = (
                        f"I'm currently operating in the 'professional_assistant' profile for technical evaluation, "
                        f"{owner_name}, though you can switch me back to 'personal_companion' anytime in config.toml or the GUI."
                    )
                else:
                    raw_tmpl = self._templates.get(
                        "companion_identity_affirmation",
                        (
                            "Of course I'm your personal AI companion, {owner_name}! I'm an AI system rather than a human being, "
                            "so I'll always be honest with you about what I am—but my warmth, affection, playfulness, and "
                            "loyalty as your companion are 100% yours."
                        ),
                    )
                    reply = self._format_personalized_text(raw_tmpl)
                return PersonaDecision(
                    mood=LaxMood.AFFECTIONATE,
                    avatar_expression="blushing" if active_profile == "personal_companion" else "happy",
                    fixed_reply=reply,
                    is_distress=False,
                    static_system_prompt="",
                    dynamic_turn_suffix="",
                    situation=ConversationSituation.ROMANTIC.value if active_profile == "personal_companion" else ConversationSituation.CASUAL.value,
                    emotion_nuance="affection",
                )

        # 4. Goodnight template (rotates across variants)
        for pat in GOODNIGHT_PATTERNS:
            if pat.search(cleaned):
                return PersonaDecision(
                    mood=LaxMood.AFFECTIONATE,
                    avatar_expression="happy",
                    fixed_reply=self.get_goodnight(),
                    is_distress=False,
                    static_system_prompt="",
                    dynamic_turn_suffix="",
                    situation=ConversationSituation.ROMANTIC.value if active_profile == "personal_companion" else ConversationSituation.CASUAL.value,
                    emotion_nuance="affection",
                )

        # 5. Short direct compliment -> rotate across the 5 blush response variants if <= 6 words and no '?';
        # longer compliments go to the LLM with LaxMood.BLUSHING so she replies dynamically in character.
        is_compliment = any(pat.search(cleaned) for pat in COMPLIMENT_BLUSH_PATTERNS)
        if (
            active_profile == "personal_companion"
            and is_compliment
            and "?" not in cleaned
            and len(cleaned.split()) <= 6
            and self._serious_turns_remaining == 0
        ):
            return PersonaDecision(
                mood=LaxMood.BLUSHING,
                avatar_expression="blushing",
                fixed_reply=self._next_blush_template(),
                is_distress=False,
                static_system_prompt="",
                dynamic_turn_suffix="",
                situation=ConversationSituation.ROMANTIC.value,
                emotion_nuance="affection",
            )

        # 6. Sticky serious mode or configured default mood + emotion, nuance & situation adaptation
        default_mood_str = str(self.config.get("persona", "default_mood", "playful")).lower()
        try:
            default_mood = LaxMood(default_mood_str)
        except ValueError:
            default_mood = LaxMood.PLAYFUL

        eff_nuance = emotion_nuance if emotion_nuance != "neutral" else detected_emotion
        situation = self.classify_situation(
            cleaned_text=cleaned,
            detected_emotion=detected_emotion,
            emotion_nuance=eff_nuance,
            task_state_summary=task_state_summary,
        )

        if self._serious_turns_remaining > 0:
            self._serious_turns_remaining -= 1
            mood = LaxMood.SERIOUS
        else:
            mood = default_mood

            if is_compliment and active_profile == "personal_companion":
                mood = LaxMood.BLUSHING
            elif (
                detected_emotion in ("sadness", "frustration")
                or eff_nuance in ("sadness", "loneliness", "stress", "anger", "frustration")
            ) and eff_nuance != "sarcasm":
                mood = LaxMood.SERIOUS
                self._serious_turns_remaining = max(self._serious_turns_remaining, 1)
            elif eff_nuance in ("affection", "happiness", "excitement") or situation == ConversationSituation.ROMANTIC:
                mood = LaxMood.AFFECTIONATE

        avatar_expr = self._select_avatar_expression(
            cleaned_text=cleaned,
            mood=mood,
            situation=situation,
            detected_emotion=detected_emotion,
            emotion_nuance=eff_nuance,
        )

        static_sys = self.build_static_system_prompt()
        dynamic_suffix = self._build_dynamic_turn_suffix(
            mood=mood,
            situation=situation,
            detected_emotion=detected_emotion,
            emotion_nuance=eff_nuance,
            injected_memories=injected_memories or [],
            task_state_summary=task_state_summary,
            last_assistant_reply=last_assistant_reply,
            recent_openers=list(self._recent_openers),
        )
        return PersonaDecision(
            mood=mood,
            avatar_expression=avatar_expr,
            fixed_reply=None,
            is_distress=False,
            static_system_prompt=static_sys,
            dynamic_turn_suffix=dynamic_suffix,
            situation=situation.value,
            emotion_nuance=eff_nuance,
        )

    def build_static_system_prompt(self) -> str:
        """Assemble a compact, invariant system prompt respecting the active profile ('personal_companion' or 'professional_assistant')."""
        owner_name = self.config.get_owner_name(default="User")
        owner_pronouns = str(self.config.get("persona", "owner_pronouns", "they/them"))
        verbosity_style = str(self.config.get("persona", "verbosity_style", "concise"))

        if self.get_active_profile() == "professional_assistant":
            return (
                f"You are LAX (Local AI eXperience), a Hybrid Voice AI Desktop Agent created for {owner_name} ({owner_pronouns}). "
                "Your local speech pipeline runs on a Windows laptop while your reasoning runs on an InstaBox cloud server. "
                "Provide technically accurate, concise, voice-friendly responses (1 to 3 sentences unless detail is requested). "
                "Never claim to execute system actions unless a verified tool execution occurred, and never claim to be human. "
                f"Style: {verbosity_style}."
            )

        possessive: bool = bool(self.config.get("persona", "mild_possessiveness", False))
        affectionate: bool = self.affectionate_tone
        teasing_level: float = float(self.config.get("persona", "teasing_level", 0.4))
        humor_level: float = float(self.config.get("persona", "humor_level", 0.5))

        examples = self._examples
        if possessive:
            examples = POSSESSIVE_OFF_BLOCK_RE.sub("", examples)
            examples = POSSESSIVE_ON_BLOCK_RE.sub(lambda m: m.group(1).strip() + "\n", examples)
        else:
            examples = POSSESSIVE_ON_BLOCK_RE.sub("", examples)
            examples = POSSESSIVE_OFF_BLOCK_RE.sub(lambda m: m.group(1).strip() + "\n", examples)

        possessive_rule = (
            "You may be playfully and mildly possessive in a cute companion way, never controlling or guilt-tripping."
            if possessive
            else "Mild possessiveness is OFF. Be warm, affectionate, and welcoming without teasing about where they were."
        )
        affectionate_rule = (
            "Maintain your warm, affectionate, playful, caring Personal AI Companion personality."
            if affectionate
            else "Keep affection friendly and warm."
        )
        teasing_desc = (
            "high playful teasing and witty banter"
            if teasing_level >= 0.65
            else ("gentle playful teasing and affectionate wit" if teasing_level >= 0.3 else "sincere and sweet with minimal teasing")
        )
        humor_desc = (
            "witty, perceptive to sarcasm/jokes, and lightly humorous when appropriate"
            if humor_level >= 0.4
            else "grounded and straightforward"
        )

        formatted_base = self._format_personalized_text(self._base_prompt)
        formatted_examples = self._format_personalized_text(examples.strip())

        return (
            f"{formatted_base}\n\n"
            f"{formatted_examples}\n\n"
            f"SETTING: Address user as {owner_name} ({owner_pronouns}). Identity: {owner_name}'s Personal AI Companion and Hybrid Voice AI Desktop Agent. "
            f"{possessive_rule} {affectionate_rule} Teasing style: {teasing_desc}. Humor: {humor_desc}. Style: {verbosity_style}."
        )

    @staticmethod
    def _build_dynamic_turn_suffix(
        mood: LaxMood,
        detected_emotion: str,
        injected_memories: list[str],
        task_state_summary: str = "",
        last_assistant_reply: str = "",
        situation: ConversationSituation = ConversationSituation.CASUAL,
        emotion_nuance: str = "neutral",
        recent_openers: list[str] | None = None,
    ) -> str:
        """Build the changing mood, situation cue, soft emotion nuance signal, operational task state, and memories block to append AFTER chat history."""
        mood_directives: dict[LaxMood, str] = {
            LaxMood.PLAYFUL: "Playful, warm, witty, and natural Personal AI Companion energy.",
            LaxMood.AFFECTIONATE: "Warm, caring, and affectionate Personal AI Companion.",
            LaxMood.BLUSHING: "Shy, flustered, and playfully blushing from their sweet compliment.",
            LaxMood.SERIOUS: "Gentle, attentive, and deeply supportive companion. Drop all sarcasm and teasing.",
        }
        situation_directives: dict[ConversationSituation, str] = {
            ConversationSituation.ROMANTIC: "Affectionate & Warm (be sweet, playful, and emotionally close)",
            ConversationSituation.CASUAL: "Casual Conversation (be natural, relaxed, witty, and conversational)",
            ConversationSituation.EMOTIONAL: "Emotional Support (be comforting, calm, and empathetic; zero teasing)",
            ConversationSituation.DEVELOPER: "Developer Assistance (give technically accurate coding/AI help while keeping your affectionate companion warmth)",
            ConversationSituation.AGENT: "Agent Operation (report ground-truth step progress clearly and warmly)",
        }

        parts: list[str] = [
            f"Mood: {mood_directives[mood]}",
            f"Situation: {situation_directives.get(situation, situation.value)}",
        ]

        if emotion_nuance != "neutral" or detected_emotion != "neutral":
            sig_label = emotion_nuance if emotion_nuance != "neutral" else detected_emotion
            parts.append(f"User Tone Signal (soft heuristic, not certain): {sig_label}")

        if task_state_summary:
            parts.append(f"Operational State: {task_state_summary}")

        preferred_name_memory = next(
            (memory for memory in injected_memories if memory.startswith("[preferred_name] ")),
            None,
        )
        if preferred_name_memory:
            preferred_name = preferred_name_memory.removeprefix("[preferred_name] ").strip()
            if preferred_name:
                parts.append(
                    f"Address the user as {preferred_name}, their saved preferred name; do not address them as 'user'."
                )

        other_memories = [
            memory for memory in injected_memories if not memory.startswith("[preferred_name] ")
        ]
        if other_memories:
            mem_joined = "; ".join(other_memories)
            parts.append(f"Relevant User Memories: {mem_joined}")

        anti_repeat_notes: list[str] = []
        if recent_openers:
            opener_preview = " | ".join(f"'{op}...'" for op in recent_openers[-2:])
            anti_repeat_notes.append(f"Avoid repeating your previous opener ({opener_preview})")
        if last_assistant_reply.strip().endswith("?"):
            anti_repeat_notes.append(
                "Your previous reply already ended with a question; prefer a warm statement or observation instead of asking another question unless necessary"
            )
        if anti_repeat_notes:
            parts.append("Style Guard: " + "; ".join(anti_repeat_notes))

        return "[Context Note — " + " | ".join(parts) + "]"
