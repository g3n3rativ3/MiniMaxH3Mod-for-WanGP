"""
MiniMax H3 RefMods -- Wan2GP plugin.

No-training "reference mods" for MiniMax H3 Ref2VA: compress an image/video
reference into a small .safetensors file once (Extract tab), then reuse it at
any strength in later generations without re-encoding it every time (Generate
tab), optionally blending several mods together. Ported from the ComfyUI
custom-node pack ComfyUI-MiniMaxH3Mod (MIT, (c) 2026 Luisa/luisacaotica) --
see README.md for how the mechanism works and its current limitations.

Design note on why this plugin has its own "Generate" section instead of
hooking the main Media Generator form: the per-model "Custom Settings" fields
Wan2GP auto-builds from a model's definition (the channel this plugin uses to
carry a RefMod selection all the way to the pipeline) are not given a stable
elem_id, so a plugin cannot bind its own rich widgets to them. Submitting a
self-contained task through the API session (the same mechanism the bundled
Sample Plugin demonstrates) sidesteps that limitation entirely and is the
supported, documented way for a plugin to drive a full generation.

The Generate panel below covers the fields most people tune day to day
(prompt, resolution, frame count, steps, flow shift, sampler, reference-image
budget, LoRAs, step-skipping accelerators, sliding window, and the sol-attn
sparsity dial) plus the RefMods themselves. Anything not exposed here still
gets a valid value: "Sync from the main form" copies every setting from
Wan2GP's own Media Generator tab (for the same model) as the starting point,
and `api_session.merge_settings_with_defaults(...)` fills in the rest from
that model's own factory defaults before submission -- so no field is ever
missing, even ones this panel doesn't have a dedicated widget for.
"""

from __future__ import annotations

import json

import gradio as gr

from shared.utils.plugins import WAN2GPPlugin

from . import core, storage
from .patches import (EXTRACT_WRAPPER_KEY, SETTING_GENERATE, STASH_KEY, install_patches,
                      install_custom_settings_passthrough,
                      install_get_model_settings_patch, install_prepare_inputs_dict_patch,
                      is_minimax_h3_ref2va, is_minimax_h3_refmod_capable)

PlugIn_Name = "MiniMax H3 RefMods"
PlugIn_Id = "H3RefMods"

# Row counts are just how many picker slots the UI draws -- they are NOT the
# model's limits. Wan2GP's own "at most 12 references: 9 images, 2 videos, 2
# audio" check is bypassed for RefMods (see patches.py's _place_refmod_ref):
# those numbers are a UI/product cap, not an architectural one. MiniMax H3
# uses RoPE positions computed at runtime, an unbounded reference loop, and
# free-running <Picture N> labels, and the ComfyUI community has verified 15
# image references working correctly. Raise these if you want more slots --
# the live counter below will keep telling you what you're actually sending.
IMAGE_ROWS = 20
VIDEO_ROWS = 6
AUDIO_ROWS = 4
NONE_CHOICE = "(none)"

# How video-kind mods behave on sliding windows after the first one. Image and
# audio mods always go to every window (that is what WanGP does with its own
# live references: src_ref_images / audio_guide are set once, before the window
# loop, and passed to every generate() call), so only the video case is a
# choice. The values are what travels in the serialized state; see
# patches.WINDOW_MODE_* for what each one does at injection time.
WINDOW_MODE_CHOICES = [
    ("First frame as a still (recommended)", "still"),
    ("Whole clip, like a live reference video", "full"),
    ("Not at all (first window only)", "first"),
]
WINDOW_MODE_DEFAULT = "still"

# How a mod is fitted to phase 1's half-size canvas on a two-phase run. Both
# are inert on a single-phase run and in phase 2, which get the full canvas.
# See patches.SHRINK_* / PHASE1_* for what each one does.
SHRINK_METHOD_CHOICES = [
    ("Re-encode (recommended)", "reencode"),
    ("Fast (resample the latent)", "fast"),
]
SHRINK_METHOD_DEFAULT = "reencode"
PHASE1_MODS_CHOICES = [
    ("Full size (recommended)", "full"),
    ("Fit to phase 1's canvas", "fit"),
]
PHASE1_MODS_DEFAULT = "full"

# Mirrors models/minimax_h3/minimax_h3_handler.py -- kept as a local constant
# so this UI doesn't need a live import of Wan2GP internals just to draw a
# dropdown. If a future Wan2GP version changes these, only this dropdown's
# labels/values would need updating, nothing else in the plugin depends on it.
FIRST_BLOCK_CACHE_STRENGTHS = [
    ("Low (0.06)", 0.06),
    ("Balanced (0.08, upstream default)", 0.08),
    ("High (0.10)", 0.10),
    ("Very High (0.12)", 0.12),
    ("Maximum (0.14)", 0.14),
]
STEPS_SKIPPING_CHOICES = [
    ("None", ""),
    ("Spectrum Feature Forecasting", "spectrum"),
    ("First Block Cache", "first_block"),
]
SAMPLE_SOLVER_CHOICES = [
    ("Euler", "euler"),
    ("RES Multistep", "res_multistep"),
    ("Ralston 2S (~2x slower)", "ralston_2s"),
]


def _diagnose(api_session, model_type, patch_error):
    """Confirm the plugin's monkeypatches are actually wired up for the
    selected model, *before* running an extraction/generation -- surfaces the
    exact failure mode that made the original bug so hard to notice (nothing
    ever raised an error; generate() just quietly ran a normal render)."""
    if not model_type:
        return "⚠️ Pick a model above first."
    lines = []
    if patch_error:
        lines.append(f"❌ Pipeline patch failed at plugin startup: {patch_error}")
    else:
        lines.append("✅ Pipeline patched (extraction / injection hooks are active).")
    try:
        model_def = api_session.get_model_def(model_type) or {}
        from . import patches as _p
        declared = [s for s in (model_def.get("custom_settings") or []) if isinstance(s, dict)]
        declared_ids = {s.get("id") for s in declared}
        passthrough = getattr(_p.install_custom_settings_passthrough,
                              _p._PASSTHROUGH_MARKER, False)
        if passthrough:
            lines.append("✅ RefMod payloads survive task submission "
                         "(collect_custom_settings_from_inputs is patched, so the selection is "
                         "carried through Wan2GP's validation without needing a custom-settings "
                         "slot).")
        elif SETTING_GENERATE in declared_ids:
            lines.append(f"⚠️ The passthrough is NOT installed, but '{model_type}' does declare "
                         f"{SETTING_GENERATE} in one of its {len(declared)} custom-settings slots, "
                         f"so payloads should still survive. Check the terminal log for "
                         f"'[H3RefMod] ERROR' at Wan2GP startup.")
        else:
            lines.append(f"❌ RefMods will silently no-op for '{model_type}': the passthrough is not "
                         f"installed and no custom-settings slot is declared, so Wan2GP drops the "
                         f"selection when the task is queued. Check the terminal log for "
                         f"'[H3RefMod] ERROR' lines at startup and please report it.")
        if SETTING_GENERATE in declared_ids:
            lines.append(f"✅ '{model_type}' also holds a declared slot ({len(declared)} of "
                         f"{_p._CUSTOM_SETTINGS_MAX} used) -- a second, independent route.")
        else:
            lines.append(f"ℹ️ No slot claimed on '{model_type}' ({len(declared)} of "
                         f"{_p._CUSTOM_SETTINGS_MAX} used by the model and other plugins). That is "
                         f"expected and not a problem: the passthrough above is what matters, and "
                         f"leaving the slot free keeps other plugins' settings working.")
    except Exception as e:
        lines.append(f"⚠️ Could not read the model definition for '{model_type}': {e!r}")
    try:
        from . import patches
        if getattr(patches.install_prepare_inputs_dict_patch, patches._PREPARE_INPUTS_PATCH_MARKER, False):
            lines.append("✅ Inline panel hook active (prepare_inputs_dict patched) -- RefMods selected "
                         "in the 'MiniMax H3 RefMods (inline)' accordion on the Media Generator page will "
                         "apply to that page's own Generate button.")
        else:
            lines.append("❌ Inline panel hook NOT active -- the inline accordion on the Media Generator "
                         "page will be visible but selections made there will have no effect. Use this "
                         "plugin's own 'Generate' tab instead, or check the terminal log for a "
                         "'[H3RefMod] prepare_inputs_dict' line explaining why.")
    except Exception as e:
        lines.append(f"⚠️ Could not check the inline panel hook status: {e!r}")
    return "\n".join(lines)


ALL_FOLDERS_CHOICE = "(all folders)"
ROOT_FOLDER_CHOICE = "(main folder only)"


def _folder_choices():
    """Choices for the folder picker above the mod rows: browse everything,
    just the root, or any one subfolder (recursively discovered, shown as
    "characters/voices"-style relative paths). Picking "(all folders)" is
    how you get back to seeing every mod again after narrowing down."""
    return [ALL_FOLDERS_CHOICE, ROOT_FOLDER_CHOICE] + storage.list_mod_folders()


def _mod_choices(kind=None, folder=ALL_FOLDERS_CHOICE):
    """[(none), name, name, ...], optionally restricted to mods of a given
    "image"/"video"/"audio" kind so a slot can only ever offer mods that
    fit it, and to a chosen folder. Names are folder-relative paths
    ("characters/tanya") so they stay unambiguous across subfolders and
    remain directly usable with storage.load_refmod()."""
    if folder == ROOT_FOLDER_CHOICE:
        list_folder, recursive = None, False
    elif not folder or folder == ALL_FOLDERS_CHOICE:
        list_folder, recursive = None, True
    else:
        list_folder, recursive = folder, True
    if kind in ("image", "video", "audio"):
        names = storage.list_refmods_by_kind(kind, folder=list_folder, recursive=recursive)
    else:
        names = storage.list_refmods(folder=list_folder, recursive=recursive)
    return [NONE_CHOICE] + names


def _refresh_mod_dropdown_updates(folder=ALL_FOLDERS_CHOICE, *current_values):
    """gr.update(...) for the folder picker followed by every mod-picker
    dropdown built by _build_mod_picker_rows, in the same
    image-then-video-then-audio order.

    ``current_values`` are those dropdowns' *current* selections, in the
    same order. Each one is kept selected and force-included in its own
    choices even when it lives outside the folder now being browsed --
    otherwise narrowing to a folder would silently drop selections made
    from other folders (and Gradio would then reject the stale value with
    "Value: x is not in the list of choices"). That's what makes it
    possible to browse folder by folder and still combine mods from
    several different folders in one generation."""
    def row_update(kind, index):
        choices = _mod_choices(kind, folder)
        current = current_values[index] if index < len(current_values) else None
        if current and current != NONE_CHOICE and current not in choices:
            choices = choices + [current]
        return gr.update(choices=choices, value=current if current else NONE_CHOICE)

    updates = [gr.update(choices=_folder_choices(), value=folder)]
    i = 0
    for _ in range(IMAGE_ROWS):
        updates.append(row_update("image", i)); i += 1
    for _ in range(VIDEO_ROWS):
        updates.append(row_update("video", i)); i += 1
    for _ in range(AUDIO_ROWS):
        updates.append(row_update("audio", i)); i += 1
    return updates


FPS_ASSUMED_FOR_DURATION_ESTIMATE = 24  # MiniMax H3's own default fps -- only used to turn a
                                        # video-kind mod's latent frame count into an estimated
                                        # seconds figure for the counter below; the real cap
                                        # generate() enforces is duration-based (<=15s), not a
                                        # frame count, and uses whatever fps the render actually
                                        # runs at.

MAX_LATENT_FRAMES = 90  # the highest "latent frames" value that still stays under MiniMax H3's
                        # native 15s reference cap once the video VAE's causal 4:1 temporal
                        # compression is accounted for -- see latent_frames_to_seconds() below;
                        # 91 already estimates to just over 15s.


def latent_frames_to_seconds(latent_frames, fps: int = FPS_ASSUMED_FOR_DURATION_ESTIMATE) -> float:
    """Same causal-VAE math the live reference-budget counter uses (see
    _format_ref_counter): approximately how many real seconds of source
    video a given "latent frames" extraction setting corresponds to."""
    latent_frames = max(1, int(latent_frames))
    t_px = (latent_frames - 1) * 4 + 1 if latent_frames > 1 else 1
    return round(t_px / fps, 1)


def seconds_to_latent_frames(seconds, fps: int = FPS_ASSUMED_FOR_DURATION_ESTIMATE) -> int:
    """Inverse of latent_frames_to_seconds() -- what "latent frames" value
    to actually extract with so the result is close to the requested number
    of seconds. Round-trips exactly for every value latent_frames_to_seconds
    itself can produce."""
    seconds = max(0.0, float(seconds))
    t_px = seconds * fps
    if t_px <= 1:
        return 1
    return max(1, round((t_px - 1) / 4) + 1)


AUDIO_LATENTS_PER_SECOND = 40  # MiniMax H3's own audio VAE: encoder downsamples by 800x at
                               # 32kHz = 40 latents/s exactly (models/minimax_h3/components/
                               # audio_autoencoder.py's own docstring) -- unlike the video
                               # estimate below, this is an exact, fps-independent rate, not
                               # an approximation.


def _source_file_count(meta, which):
    """How many source files of a given kind ("img" / "vid") went into a
    mod, read from the "{n} img, {m} vid" tag every extraction writes.
    Falls back to 1 when the tag is missing or unparseable (mods from
    older versions, or hand-made ones), since a mod always came from at
    least one file."""
    import re as _re
    for tag in (meta.get("tags") or []):
        m = _re.match(r"\s*(\d+)\s*img\s*,\s*(\d+)\s*vid\s*", str(tag))
        if m:
            return int(m.group(1) if which == "img" else m.group(2))
    return 1


def _format_ref_counter(row_pairs):
    """A live 'how close to MiniMax H3 Ref2VA's own native reference caps am
    I' readout, from the current (mod_name, strength) values of every
    picker row (image rows, then video rows, then audio rows, any order
    internally). Mirrors exactly what _inject_refmods will actually send at
    generation time: rows with no mod picked or strength<=0 are skipped,
    and -- critically -- an image-kind mod counts once *per frame it
    contains* (see patches.py's _inject_refmods: a multi-image stack gets
    split into one reference per frame), not once per mod. Video- and
    audio-kind mods, by contrast, each go into their own native reference
    slot no matter how many are picked, so what actually matters for them
    is total duration (each against its own, separate 15-second budget --
    video and audio don't share one)."""
    n_images = 0
    video_latent_frames = 0
    audio_seconds_total = 0.0
    n_video_files = 0
    n_audio_files = 0
    for name, strength in row_pairs:
        try:
            strength = float(strength)
        except (TypeError, ValueError):
            continue
        if not name or name == NONE_CHOICE or strength <= 0:
            continue
        try:
            meta = storage.read_refmod_meta(storage.mod_path(name))
        except Exception:
            meta = None
        if meta is None:
            continue
        kind = meta.get("kind", "image")
        latent_t = max(1, int(meta.get("latent_t", 1)))
        if kind == "image":
            n_images += latent_t
        elif kind == "video":
            t_px = (latent_t - 1) * 4 + 1 if latent_t > 1 else 1  # undo the causal 4:1 compression
            video_latent_frames += t_px
            n_video_files += _source_file_count(meta, "vid")
        else:  # "audio"
            audio_seconds_total += latent_t / AUDIO_LATENTS_PER_SECOND
            # Audio extraction takes exactly one file per mod, so each
            # selected audio mod is one source file.
            n_audio_files += 1
    video_seconds = video_latent_frames / FPS_ASSUMED_FOR_DURATION_ESTIMATE
    # The 9 / 15s / 15s figures are MiniMax's *documented* reference budget,
    # which this plugin no longer enforces on RefMods (see patches.py's
    # _place_refmod_ref). They stay here purely as a reference point: the
    # model demonstrably works past them (15 image references verified by
    # the ComfyUI community), but that is past what MiniMax documents, so
    # the counter flags it as "beyond documented" rather than as an error.
    img_mark = "🔶" if n_images > 9 else "▫️" if n_images == 0 else "✅"
    vid_mark = "🔶" if video_seconds > 15 else "▫️" if video_seconds == 0 else "✅"
    aud_mark = "🔶" if audio_seconds_total > 15 else "▫️" if audio_seconds_total == 0 else "✅"
    notes = []
    if n_images > 9:
        notes.append(f"{n_images} images is past MiniMax's documented 9 (a multi-image mod counts "
                     f"once per image it contains). Verified to work up to ~15; expect more VRAM "
                     f"use and, at some point, attention dilution.")
    if video_seconds > 15:
        notes.append("video total is past the documented 15s budget.")
    if audio_seconds_total > 15:
        notes.append("audio total is past the documented 15s budget.")
    note = (" -- " + " ".join(notes)) if notes else ""
    vid_files = f" from {n_video_files} file{'s' if n_video_files != 1 else ''}" if n_video_files else ""
    aud_files = f" from {n_audio_files} file{'s' if n_audio_files != 1 else ''}" if n_audio_files else ""
    return (f"{img_mark} **Images: {n_images}** (documented budget: 9)&nbsp;&nbsp;&nbsp;"
           f"{vid_mark} **Video: ~{video_seconds:.1f}s**{vid_files} "
           f"(documented: 15s, at {FPS_ASSUMED_FOR_DURATION_ESTIMATE}fps)&nbsp;&nbsp;&nbsp;"
           f"{aud_mark} **Audio: {audio_seconds_total:.1f}s**{aud_files} (documented: 15s)"
           f"{note}")


# Which models can encode a mod. Every MiniMax H3 model shares one VAE
# *encoder* -- the image checkpoints re-tune the decoder and post_quant_conv
# only -- so a mod comes out the same whichever of these does the encoding,
# and the choice is really about which model you already have loaded.
#
# The image models cannot encode *audio*: they are built with audio_vae=None,
# which patches.py refuses up front with a message rather than crashing.
EXTRACT_BASE_MODEL_TYPES = [
    "minimax_h3_ref2va", "minimax_h3_ref2va_pruned",
    "minimax_h3_image", "minimax_h3_image_pruned",   # MiniMax-H3-Image (v19.29+)
    "minimax_p_h3_image",                            # P-H3-Image, renamed in v19.29
]
# Base types with no audio VAE. "minimax_h3_image" is P-H3-Image on a WanGP
# older than v19.29 and MiniMax-H3-Image on a newer one; either way it is an
# image model with no audio, so the one list covers both namings.
IMAGE_BASE_MODEL_TYPES = ("minimax_h3_image", "minimax_h3_image_pruned", "minimax_p_h3_image")


def _model_choices(api_session):
    try:
        records = api_session.list_model_defs(base_model_type=EXTRACT_BASE_MODEL_TYPES)
    except Exception as e:
        print(f"[H3RefMod] could not list MiniMax H3 models: {e!r}")
        records = []
    return [(r.get("name") or r.get("model_type"), r.get("model_type")) for r in records]


def _is_image_model_choice(api_session, model_type):
    """Whether the selected model is one of the image ones (no audio VAE).
    Asks WanGP for the model's base type, so a finetune under any name is
    classified correctly; falls back to the name itself."""
    if not model_type:
        return False
    base = ""
    try:
        base = str((api_session.get_model_def(model_type) or {}).get("architecture") or "")
    except Exception:
        pass
    return (base or str(model_type)).startswith(IMAGE_BASE_MODEL_TYPES)


DEFAULT_MODEL_TYPE = "minimax_h3_ref2va_pruned"  # "MiniMax H3 Ref2VA Pruned 20B"


def _default_model_choice(model_choices):
    """Preselect MiniMax H3 Ref2VA Pruned 20B at startup -- the lighter,
    faster variant most people running this plugin day to day will have
    installed. Falls back to whatever's first if that exact model, or any
    other model whose name mentions "pruned", isn't available."""
    for _, model_type in model_choices:
        if model_type == DEFAULT_MODEL_TYPE:
            return model_type
    for display_name, model_type in model_choices:
        if "pruned" in str(display_name).lower():
            return model_type
    return model_choices[0][1] if model_choices else None


def _panel_options(extra):
    """The non-row widgets _build_mod_picker_rows appends, read back by
    position: window mode, shrink method, phase-1 mods. Missing values fall
    back to their defaults, so an older layout keeps working."""
    def pick(index, default):
        value = extra[index] if len(extra) > index else None
        return value or default
    return {"window_mode": pick(0, WINDOW_MODE_DEFAULT),
            "shrink_method": pick(1, SHRINK_METHOD_DEFAULT),
            "phase1_mods": pick(2, PHASE1_MODS_DEFAULT)}


def _library_rows(folder=None):
    """Table rows for the Library tab. ``folder`` follows the same picker
    convention as _mod_choices: None/ALL_FOLDERS_CHOICE lists every mod in
    every subfolder, ROOT_FOLDER_CHOICE lists only the main folder, and any
    other value lists that subfolder (and below)."""
    if folder == ROOT_FOLDER_CHOICE:
        list_folder, recursive = None, False
    elif not folder or folder == ALL_FOLDERS_CHOICE:
        list_folder, recursive = None, True
    else:
        list_folder, recursive = folder, True
    return [[i["name"], i["kind"], i["mode"], i["tokens"],
             (f'{i["prompt_view"]}px' if i.get("prompt_view") else "--"),
             i["size_mb"], i["concept_type"], i["description"]]
            for i in storage.list_refmods_info(folder=list_folder, recursive=recursive)]


def _library_mod_names(folder=None):
    """Just the folder-relative names for the Library's own dropdowns,
    honouring the same folder filter as _library_rows()."""
    if folder == ROOT_FOLDER_CHOICE:
        return storage.list_refmods(folder=None, recursive=False)
    if not folder or folder == ALL_FOLDERS_CHOICE:
        return storage.list_refmods(folder=None, recursive=True)
    return storage.list_refmods(folder=folder, recursive=True)



def _lora_choices(api_session, model_type):
    if not model_type:
        return []
    try:
        info = api_session.list_loras(model_type)
    except Exception as e:
        print(f"[H3RefMod] could not list LoRAs for {model_type}: {e!r}")
        return []
    return list(info.get("loras") or [])


class MiniMaxH3RefModsPlugin(WAN2GPPlugin):
    def __init__(self):
        super().__init__()
        self.name = PlugIn_Name
        self.version = "0.48.0"
        self.description = ("No-training reference mods for MiniMax H3: compress a reference "
                            "into a small file once, reuse it at any strength without "
                            "re-encoding it every generation.")
        self._patch_error = install_patches()

    def setup_ui(self):
        self.request_component("state")
        self.request_component("model_choice_target")
        self.request_component("wangp_model_choice_target")  # legacy/alternate name, harmless if absent
        self.request_global("get_current_model_settings")
        self.request_global("refresh_model_defs")
        self.request_global("prepare_inputs_dict")
        self.request_global("get_state_model_type")
        self.request_global("get_model_settings")
        self.request_global("get_base_model_type")
        self.request_global("collect_custom_settings_from_inputs")
        self.add_tab(tab_id=PlugIn_Id, label=PlugIn_Name, component_constructor=self.create_ui)
        self.insert_after(target_component_id="loras_multipliers",
                          new_component_constructor=self._build_inline_refmods_section)

    def post_ui_setup(self, components):
        """Wan2GP builds its whole model catalog (``models_def``, what
        ``get_model_def()`` reads from) once, at import time, well before any
        plugin is loaded -- so the ``family_handler.query_model_def`` patch
        installed in ``__init__`` (see patches.py) has no effect on entries
        already cached by then, even though the patch itself is correctly in
        place. ``self.refresh_model_defs`` (a global, only available once
        Wan2GP finishes injecting plugin globals -- i.e. here, not in
        ``__init__``) is Wan2GP's own supported way to rebuild that catalog
        on demand; calling it once now forces every MiniMax H3 model
        definition to be recomputed through our now-patched function, so the
        two RefMod custom_settings actually end up in the cache the rest of
        Wan2GP reads from."""
        if getattr(self, "_post_ui_setup_done", False):
            return {}  # Wan2GP appears to call post_ui_setup more than once at startup;
                      # everything below is safe to repeat but noisy/wasteful, so skip it.
        self._post_ui_setup_done = True

        # This is what actually carries a RefMod selection through task
        # submission. Wan2GP caps a model at 5 custom settings and truncates
        # the rest, so a declared slot is no longer something this plugin can
        # count on having; see install_custom_settings_passthrough.
        err = install_custom_settings_passthrough(
            getattr(self, "collect_custom_settings_from_inputs", None), self.set_global)
        if err:
            print(f"[H3RefMod] ERROR: {err} Use 'Check setup for this model' in the plugin tab, "
                  f"and please report this.")
        else:
            print("[H3RefMod] RefMod selections now survive task submission whatever else "
                  "declares custom settings (collect_custom_settings_from_inputs patched)")

        refresh = getattr(self, "refresh_model_defs", None)
        if callable(refresh):
            try:
                refresh()
                print("[H3RefMod] refreshed Wan2GP's model catalog so the RefMod custom_settings "
                     "declaration takes effect on cached MiniMax H3 model definitions")
            except Exception as e:
                print(f"[H3RefMod] refresh_model_defs() failed ({e!r}); MiniMax H3 model "
                     "definitions may still be missing the RefMod custom_settings -- use "
                     "'Check setup for this model' in the plugin tab to confirm.")
        else:
            print("[H3RefMod] refresh_model_defs was not exposed by Wan2GP's plugin globals; "
                 "RefMods will likely not take effect until Wan2GP is restarted after this "
                 "plugin was enabled. Use 'Check setup for this model' in the plugin tab to confirm.")

        get_base_mt = getattr(self, "get_base_model_type", None)
        if not callable(get_base_mt):
            print("[H3RefMod] get_base_model_type was not exposed by Wan2GP's plugin globals; "
                 "a MiniMax H3 Ref2VA finetune whose own model_type name doesn't start with "
                 "'minimax_h3_ref2va' (e.g. a custom-named checkpoint) may not be recognized -- "
                 "the inline panel would stay hidden for it, and RefMods wouldn't apply even if "
                 "selected through the plugin's own 'Generate' tab.")
            get_base_mt = None

        orig_prepare = getattr(self, "prepare_inputs_dict", None)
        get_state_mt = getattr(self, "get_state_model_type", None)
        if callable(orig_prepare) and callable(get_state_mt):
            err = install_prepare_inputs_dict_patch(orig_prepare, get_state_mt, self.set_global, get_base_mt)
            if err:
                print(f"[H3RefMod] {err}")
        else:
            print("[H3RefMod] prepare_inputs_dict / get_state_model_type were not exposed by "
                 "Wan2GP's plugin globals; the inline RefMods panel on the Media Generator page "
                 "will be visible but will not affect generations from that page's own Generate "
                 "button. Use the plugin's own 'Generate' tab instead.")

        orig_get_model_settings = getattr(self, "get_model_settings", None)
        if callable(orig_get_model_settings):
            err2 = install_get_model_settings_patch(orig_get_model_settings, self.set_global, get_base_mt)
            if err2:
                print(f"[H3RefMod] {err2}")
        else:
            print("[H3RefMod] get_model_settings was not exposed by Wan2GP's plugin globals; "
                 "a RefMod change right before clicking Generate (with no other field touched "
                 "in between) may not always be picked up from the inline panel -- change any "
                 "other field (e.g. click into the prompt box) once after picking mods as a "
                 "workaround, or use the plugin's own 'Generate' tab instead.")
        return {}

    # ── Inline panel injected onto the Media Generator page ───────────────

    def _build_inline_refmods_section(self):
        # Wan2GP hands plugins their requested components out of generate_media_tab's
        # own locals(), so the key is the Python *variable* name ("model_choice_target"),
        # not the elem_id ("wangp_model_choice_target"). Try both so this works across
        # Wan2GP versions regardless of which name a given build exposes.
        target = getattr(self, "model_choice_target", None) or getattr(self, "wangp_model_choice_target", None)
        # Default to visible (matches the previous, always-shown behavior) rather than
        # hidden: there's no confirmed signal that fires on the very first page load
        # (only on an actual model switch), so defaulting to hidden could strand the
        # panel out of sight for anyone who already has a MiniMax H3 Ref2VA model
        # selected by default and hasn't touched the model dropdown yet. The .change()
        # handler below still correctly hides it the moment any model switch happens.
        with gr.Accordion("MiniMax H3 RefMods (inline)", open=False) as accordion:
            gr.Markdown(
                "Applies to **MiniMax H3 Ref2VA**, **FL2VA** (ControlNet included) and "
                "**MiniMax-H3-Image** and **P-H3-Image** -- every other "
                "field on this page (resolution, frame count, steps, attention mode, memory "
                "profile, output filename, etc.) is untouched and works exactly as normal. "
                "Extract new RefMods from the **MiniMax H3 RefMods** tab. Selecting a mod here "
                "applies immediately to generations started from *this page's* own Generate "
                "button -- no separate submission needed.")
            mod_rows = self._build_mod_picker_rows()
            status = gr.Markdown("*No RefMods selected.*")

        widgets = [c for row in mod_rows for c in row]

        def apply_selection(state, *vals):
            rows = []
            n_rows = IMAGE_ROWS + VIDEO_ROWS + AUDIO_ROWS
            for i in range(n_rows):
                mdd, strength, influence = vals[i * 3], vals[i * 3 + 1], vals[i * 3 + 2]
                if mdd and mdd != NONE_CHOICE and strength > 0:
                    rows.append({"mod": mdd, "strength": float(strength),
                                 "influence_pct": float(influence)})
            extra = list(vals[n_rows * 3:])
            payload = {"rows": rows, "retention": 1.0, "scramble_seed": -1, "curve": None,
                       **_panel_options(extra)}
            if not isinstance(state, dict):
                return state, "⚠️ Could not access session state -- try reloading the page."
            if rows:
                state[STASH_KEY] = json.dumps(payload)
                msg = f"✅ {len(rows)} RefMod(s) armed for the next MiniMax H3 Ref2VA generation from this page."
            else:
                state.pop(STASH_KEY, None)
                msg = "*No RefMods selected.*"
            return state, msg

        for w in widgets:
            w.change(fn=apply_selection, inputs=[self.state] + widgets, outputs=[self.state, status], queue=False)

        if target is not None:
            get_base_mt = getattr(self, "get_base_model_type", None)

            def update_visibility(target_value):
                model_type = str(target_value or "").split("|", 1)[0].strip()
                return gr.update(visible=is_minimax_h3_refmod_capable(model_type, get_base_mt))

            target.change(fn=update_visibility, inputs=[target], outputs=[accordion], queue=False)
        else:
            print("[H3RefMod] neither 'model_choice_target' nor 'wangp_model_choice_target' was "
                 "exposed by Wan2GP -- the inline panel will stay visible for every model instead "
                 "of only MiniMax H3 Ref2VA ones (it still has no effect on other models, this "
                 "only affects whether it's shown).")

        return accordion

    def _submit(self, api_session, model_type, overrides, callbacks):
        """Build a full, validated settings dict for ``model_type`` -- starting
        from that model's own factory defaults, then applying ``overrides`` --
        and submit it. Any field this plugin doesn't have a widget for still
        gets a sane, model-correct value this way."""
        payload = dict(overrides)
        payload["model_type"] = model_type  # always wins, even if overrides (e.g. a synced
                                            # main-form snapshot) carried a different one
        merged = api_session.merge_settings_with_defaults(payload)
        merged["model_type"] = model_type
        job = api_session.submit_task(merged, callbacks=callbacks)
        return job.result()

    # ── Extract ─────────────────────────────────────────────────────────

    def _build_mod_picker_rows(self):
        """A folder picker + "Refresh mod list" button + a live
        reference-budget counter, followed by IMAGE_ROWS image-kind +
        VIDEO_ROWS video-kind + AUDIO_ROWS audio-kind mod picker rows
        (dropdown restricted to that kind, plus strength), matching MiniMax
        H3 Ref2VA's own native reference caps. The folder picker, refresh
        button and counter live here (above the rows, for visibility) and
        are fully wired before returning. Returns the flat list of
        (dropdown, strength) pairs, image rows first, then video rows, then
        audio rows -- callers must keep that same order when reading values
        back (_refresh_mod_dropdown_updates() above does too)."""
        with gr.Row():
            folder_dd = gr.Dropdown(choices=_folder_choices(), value=ALL_FOLDERS_CHOICE,
                                    label="Folder", scale=3,
                                    info="Narrow the mod lists below to one subfolder of "
                                         "loras/refmods_plugin/minimax_h3/. Pick "
                                         f"'{ALL_FOLDERS_CHOICE}' to go back to seeing everything.")
            refresh_btn = gr.Button("🔄 Refresh mod list", size="sm", scale=1)
        counter = gr.Markdown(_format_ref_counter([]))
        mod_rows = []
        gr.Markdown(f"**Image RefMods** (up to {IMAGE_ROWS}; leave a row on `{NONE_CHOICE}` to skip it)")
        for i in range(IMAGE_ROWS):
            with gr.Row():
                mdd = gr.Dropdown(choices=_mod_choices("image"), value=NONE_CHOICE,
                                  label=f"Image Mod {i + 1}", scale=3)
                strength = gr.Slider(0.0, 2.0, value=1.0, step=0.01, label="Strength", scale=2)
                influence = gr.Slider(0, 100, value=100, step=1, label="Influence", scale=2)
                mod_rows.append((mdd, strength, influence))
        gr.Markdown(f"**Video RefMods** (up to {VIDEO_ROWS}; leave a row on `{NONE_CHOICE}` to skip it)")
        for i in range(VIDEO_ROWS):
            with gr.Row():
                mdd = gr.Dropdown(choices=_mod_choices("video"), value=NONE_CHOICE,
                                  label=f"Video Mod {i + 1}", scale=3)
                strength = gr.Slider(0.0, 2.0, value=1.0, step=0.01, label="Strength", scale=2)
                influence = gr.Slider(0, 100, value=100, step=1, label="Influence", scale=2)
                mod_rows.append((mdd, strength, influence))
        gr.Markdown(f"**Audio RefMods** (up to {AUDIO_ROWS}; leave a row on `{NONE_CHOICE}` to skip it)")
        for i in range(AUDIO_ROWS):
            with gr.Row():
                mdd = gr.Dropdown(choices=_mod_choices("audio"), value=NONE_CHOICE,
                                  label=f"Audio Mod {i + 1}", scale=3)
                strength = gr.Slider(0.0, 2.0, value=1.0, step=0.01, label="Strength", scale=2)
                # Audio references take AUDIO_COND_TIMESTEP and build_row_timesteps
                # has no per-span mechanism for them, so there is no influence to
                # set here. Kept as a hidden placeholder so every row has the same
                # three widgets and the readers below can use one stride.
                influence = gr.Slider(0, 100, value=100, step=1, label="Influence", scale=2, visible=False)
                mod_rows.append((mdd, strength, influence))

        picker_outputs = [folder_dd] + [r[0] for r in mod_rows]
        # The current selections are passed in as well so switching folders
        # can preserve them (see _refresh_mod_dropdown_updates) -- without
        # that, narrowing to a folder would drop any mod picked from a
        # different one and Gradio would reject the now-stale value.
        picker_inputs = [folder_dd] + [r[0] for r in mod_rows]
        refresh_btn.click(fn=_refresh_mod_dropdown_updates, inputs=picker_inputs,
                          outputs=picker_outputs, queue=False)
        folder_dd.change(fn=_refresh_mod_dropdown_updates, inputs=picker_inputs,
                         outputs=picker_outputs, queue=False)

        def update_counter(*vals):
            n = len(mod_rows)
            pairs = [(vals[i * 3], vals[i * 3 + 1]) for i in range(n)]
            return _format_ref_counter(pairs)

        row_widgets = [c for row in mod_rows for c in row]
        for w in row_widgets:
            w.change(fn=update_counter, inputs=row_widgets, outputs=[counter], queue=False)

        with gr.Row():
            shrink_method = gr.Dropdown(
                label="Shrink method (two-phase)", choices=SHRINK_METHOD_CHOICES,
                value=SHRINK_METHOD_DEFAULT, scale=1,
                info="Only used when something shrinks a mod (Mods in phase 1 set to Fit). "
                     "Re-encode decodes it, resizes the picture and encodes it again -- averaging "
                     "latent cells instead blurs fine detail, faces first.")
            phase1_mods = gr.Dropdown(
                label="Mods in phase 1 (two-phase)", choices=PHASE1_MODS_CHOICES,
                value=PHASE1_MODS_DEFAULT, scale=1,
                info="Phase 1 renders at half resolution and is where identity is settled, so a "
                     "mod is left at its extracted size there by default. It costs several times "
                     "more reference tokens, which in practice is a small share of the sequence. "
                     "Fit shrinks it instead -- try that if phase 1 gets slow.")

        window_mode = gr.Dropdown(
            label="Video mods on sliding windows 2, 3, ...",
            choices=WINDOW_MODE_CHOICES, value=WINDOW_MODE_DEFAULT,
            info="Only matters when Number of frames needs more than one window. Image and "
                 "audio mods always reach every window, exactly like a live reference does. "
                 "Video mods have a known quirk: given whole to a later window, a few of their "
                 "own frames can surface at the window boundary. 'First frame as a still' keeps "
                 "the identity without the motion that causes that.")

        # Appended as one-element pseudo-rows so both callers (inline panel and
        # the plugin's own Generate tab) pick them up through the same flat
        # widget list, from index (IMAGE_ROWS+VIDEO_ROWS+AUDIO_ROWS)*2 on, in
        # this order.
        return mod_rows + [(window_mode,), (shrink_method,), (phase1_mods,)]

    def _build_extract_section(self, api_session, model_dd):
        gr.Markdown("### Extract a RefMod\n"
                    "Turn one or more reference images (and/or one reference video) into a small "
                    "saved file. This briefly runs a real generation task on the model selected "
                    "above so it can reuse its already-loaded VAE -- you'll see the usual progress "
                    "bar for a few seconds, then **no video is produced on purpose**: the mod file "
                    "is what was created. Check the status line below for confirmation.")
        with gr.Row():
            name = gr.Textbox(label="Mod name", value="my_concept",
                              info="A plain name saves to the main folder. Include a path "
                                   "(characters/tanya) to save into a subfolder instead -- it's "
                                   "created automatically if it doesn't exist.")
            mode = gr.Radio(label="Mode", choices=["training", "encode"], value="training",
                            info="encode = full fidelity (identical to a live reference), best for a "
                                 "precise face/identity. training = approximate (pooling discards "
                                 "fine detail), best for a general concept/style/pose where "
                                 "approximation is fine.")
        with gr.Row():
            ref_images = gr.Files(label="Reference image(s)", file_types=["image"], file_count="multiple")
            ref_videos = gr.Files(label="Reference video(s)", file_types=["video"], file_count="multiple")
        gr.Markdown("*Add as many reference images and videos as you like -- every one is encoded "
                   "and stacked into this single mod. (Wan2GP's own form is limited to 2 reference "
                   "videos, but that's a UI cap, not a model one, and it doesn't apply here.)*")
        ref_audio = gr.Audio(label="Reference audio (optional)", type="filepath")
        gr.Markdown("*Audio can't be combined with image/video sources in the same mod (their "
                   "encoded shapes are structurally different) -- providing audio here along "
                   "with images/video is refused with a clear error rather than mixed. Always "
                   "extracted at full fidelity; 'Mode' above doesn't apply to audio.*")
        audio_duration_warning = gr.Markdown("")
        image_model_audio_note = gr.Markdown("", visible=False)
        remove_background_images_ref = gr.Dropdown(
            choices=[("Keep Backgrounds behind all Reference Images", 0),
                    ("Remove Background behind People / Objects", 1)],
            value=0,
            label="Automatic Removal of Background behind People or Objects in Reference Images",
            info="Same background removal Wan2GP's own Media Generator uses for reference images "
                 "-- only applies to the image(s) above, not to reference videos.")
        with gr.Accordion("Advanced", open=True):
            with gr.Row():
                ref_resolution = gr.Slider(256, 2048, value=1024, step=64, label="Ref resolution (short edge, px)",
                                           info="Cap, never an upscale: a source whose short edge is "
                                                "already below this is encoded untouched. Feeds the DiT.")
                enc_resolution = gr.Slider(256, 2048, value=core.ENC_MAX_EDGE, step=64,
                                           label="Prompt-view resolution (long edge, px)",
                                           info="Feeds Qwen3-VL, the channel that binds this mod to its "
                                                "<Picture N> label in the prompt. Default matches what a "
                                                "live reference gets. Lower = fewer vision tokens, weaker "
                                                "recognition. Video mods are capped lower (they store "
                                                "several frames).")
                pool_h = gr.Slider(2, 64, value=16, step=2, label="Pool grid height (training mode)",
                                   info="Training mode. Bigger grid = more detail, more tokens.")
                pool_w = gr.Slider(2, 64, value=16, step=2, label="Pool grid width (training mode)",
                                   info="Training mode. Same as height, other axis.")
            pool_warning = gr.Markdown("")
            encode_mode_note = gr.Markdown(
                "ℹ️ **Mode is set to `encode`, so Pool grid and Identity refinement steps do "
                "nothing** -- the latent is kept at full VAE resolution, there is no pooled grid "
                "to size and nothing to refine *towards* (the full encode is already the target). "
                "Changing them produces a byte-for-byte identical mod. Switch Mode to `training` "
                "to use them.", visible=False)
            with gr.Row():
                latent_frames = gr.Slider(0.1, latent_frames_to_seconds(MAX_LATENT_FRAMES),
                                          value=latent_frames_to_seconds(16), step=0.1,
                                          label="Reference duration to use (seconds) -- video AND audio",
                                          info="Approximate real seconds kept from the source, for a "
                                               "video-kind ref **or** an audio-kind ref (whichever you're "
                                               "extracting) -- always double-check this before extracting "
                                               "audio, since it defaults to a short video-sized value and "
                                               "audio has no separate duration control of its own. "
                                               "MiniMax H3's native 15s reference cap is a **shared** "
                                               "budget within its own kind -- **if a generation combines "
                                               "two video-kind (or two audio-kind) mods, their durations "
                                               "add together, so one mod near 14.9s leaves no room for a "
                                               "second one of the same kind alongside it.**")
                identity = gr.Slider(0, 2000, value=500, step=50, label="Identity refinement steps (training mode)",
                                     info="Training mode. Higher = truer to original, but it converges "
                                          "around 200 steps and is flat after that -- 500 and 2000 give "
                                          "the same file. 0 skips it.")
                multiplier = gr.Slider(1, 10, value=1, step=1, label="Repeat multiplier",
                                       info="Repeats the mod. Higher = stronger effect, bigger file.")
                max_tokens = gr.Slider(0, 65536, value=65536, step=512, label="Max tokens (0 = no cap)",
                                       info="Max tokens allowed. 0 = unlimited.")
            description = gr.Textbox(
                label="keyword - description", lines=2,
                info="Text note only. Model never reads it.")
        with gr.Accordion("Misc.", open=False):
            concept_type = gr.Dropdown(
                label="Concept type", choices=list(core.CONCEPT_TYPES), value="generic",
                info="Label only. No effect on generation.")
            save = gr.Checkbox(label="Save to disk", value=True,
                               info="Off = test run, nothing saved.")
        extract_btn = gr.Button("Extract & Save RefMod", variant="primary")
        extract_status = gr.Textbox(label="Status", interactive=False, lines=3)

        def update_pool_warning(concept_type, mode, pool_h, pool_w):
            w = core.identity_training_pool_warning(concept_type, mode, int(pool_h), int(pool_w))
            return f"⚠️ {w}" if w else ""

        for w in (concept_type, mode, pool_h, pool_w):
            w.change(fn=update_pool_warning, inputs=[concept_type, mode, pool_h, pool_w],
                    outputs=[pool_warning], queue=False)

        def update_mode_controls(mode_value):
            # These three are read only on the "training" branch of the
            # extractor (see patches._run_extraction: encode keeps the raw VAE
            # latent and records optimize_steps=0). Showing them as live
            # controls in encode mode invites setting them and getting an
            # identical file back, so hide them and say why.
            training = mode_value == "training"
            return (gr.update(visible=training), gr.update(visible=training),
                    gr.update(visible=training), gr.update(visible=not training))

        mode.change(fn=update_mode_controls, inputs=[mode],
                    outputs=[pool_h, pool_w, identity, encode_mode_note], queue=False)

        def update_image_model_note(model_type, audio_path):
            # The image models are built with audio_vae=None, so they cannot
            # encode audio at all. Say so as soon as the pair is selected,
            # rather than letting Extract fail on it.
            if not (audio_path and _is_image_model_choice(api_session, model_type)):
                return gr.update(visible=False, value="")
            return gr.update(visible=True, value=(
                "⚠️ **The selected model cannot extract an audio mod.** MiniMax-H3-Image and "
                "P-H3-Image generate still images and are built without an audio VAE, so there "
                "is nothing to encode the audio with. Pick a Ref2VA model above for this one -- "
                "the resulting mod works on every MiniMax H3 model all the same."))

        for w in (model_dd, ref_audio):
            w.change(fn=update_image_model_note, inputs=[model_dd, ref_audio],
                     outputs=[image_model_audio_note], queue=False)

        def update_audio_duration_warning(audio_path, current_seconds):
            if not audio_path:
                return ""
            try:
                import soundfile as sf
                info = sf.info(audio_path)
                real_seconds = info.frames / info.samplerate
            except Exception:
                return ""
            if real_seconds > float(current_seconds) + 0.15:
                return (f"⚠️ This audio file is ~{real_seconds:.1f}s long, but 'Reference duration "
                       f"to use' above is only set to {float(current_seconds):.1f}s -- only the "
                       f"first {float(current_seconds):.1f}s will be kept. Raise it (up to "
                       f"{latent_frames_to_seconds(MAX_LATENT_FRAMES)}s) to use more of this "
                       f"recording.")
            return ""

        for w in (ref_audio, latent_frames):
            w.change(fn=update_audio_duration_warning, inputs=[ref_audio, latent_frames],
                    outputs=[audio_duration_warning], queue=False)

        def do_extract(model_type, name, mode, concept_type, ref_images, ref_videos, ref_audio,
                       remove_background_images_ref, ref_resolution, enc_resolution, pool_h, pool_w,
                       latent_frames, identity, multiplier, max_tokens, description, save):
            if not model_type:
                return "Pick a MiniMax H3 Ref2VA model above first."
            image_paths = [f.name if hasattr(f, "name") else f for f in (ref_images or [])]
            video_paths = [f.name if hasattr(f, "name") else f for f in (ref_videos or [])]
            if not image_paths and not video_paths and not ref_audio:
                return "Add at least one reference image, video, or audio file."
            if ref_audio and (image_paths or video_paths):
                return ("Audio can't be combined with image/video sources in the same mod -- "
                       "clear the image/video fields to extract an audio-only mod, or clear "
                       "the audio field to extract an image/video mod.")
            spec = {
                "name": name, "mode": mode, "concept_type": concept_type,
                "image_paths": image_paths, "video_paths": video_paths,
                "audio_path": ref_audio,
                "remove_background_images_ref": int(remove_background_images_ref or 0),
                "ref_resolution": int(ref_resolution), "enc_resolution": int(enc_resolution),
                "pool_h": int(pool_h), "pool_w": int(pool_w),
                "latent_frames": seconds_to_latent_frames(latent_frames), "identity": int(identity),
                "multiplier": int(multiplier), "max_tokens": int(max_tokens),
                "description": description or "", "save": bool(save),
            }
            log = {"lines": []}

            class ExtractCallbacks:
                def on_status(self, status):
                    if status:
                        log["lines"].append(str(status))

                def on_progress(self, update):
                    pass

            try:
                self._submit(api_session, model_type,
                            {"video_length": 107,
                             # Rides inside the single declared slot: Wan2GP keeps only the
                             # first 5 custom settings per model and MiniMax H3 now declares
                             # 4 of its own, so a second slot of ours would be dropped.
                             "custom_settings": {SETTING_GENERATE: json.dumps({EXTRACT_WRAPPER_KEY: spec})}},
                            ExtractCallbacks())
            except Exception as e:
                return f"Extraction task failed to run: {e!r}"
            tail = "\n".join(log["lines"][-6:])
            ok = ("Done -- check the Library tab (Refresh) to see the saved mod." if any(
                    "saved" in l.lower() for l in log["lines"]) else
                  "Task finished, but no confirmation line was captured -- check the terminal log.")
            return (tail + ("\n" if tail else "") + ok) if tail else ok

        extract_btn.click(
            fn=do_extract,
            inputs=[model_dd, name, mode, concept_type, ref_images, ref_videos, ref_audio,
                   remove_background_images_ref, ref_resolution, enc_resolution, pool_h, pool_w,
                   latent_frames, identity, multiplier, max_tokens, description, save],
            outputs=[extract_status],
            queue=False,
        )

    # ── Library ─────────────────────────────────────────────────────────

    def _build_library_section(self):
        gr.Markdown("### Saved RefMods\n"
                    "Mods live in `loras/refmods_plugin/minimax_h3/`. "
                    "Mods produced by the ComfyUI-MiniMaxH3Mod pack use the same file format and "
                    "can be dropped into that folder directly. **Subfolders are supported** -- "
                    "make any folder structure you like inside that directory to sort your mods, "
                    "and use the Folder picker below (here and in the mod pickers) to browse it. "
                    "Mods in subfolders are named by their relative path (`characters/tanya`).")
        with gr.Row():
            library_folder_dd = gr.Dropdown(choices=_folder_choices(), value=ALL_FOLDERS_CHOICE,
                                            label="Folder", scale=3,
                                            info=f"Pick '{ALL_FOLDERS_CHOICE}' to go back to "
                                                 f"seeing every mod again.")
            refresh_btn = gr.Button("Refresh", scale=1)
        table = gr.Dataframe(
            headers=["name", "kind", "mode", "DiT tokens", "prompt view", "size (MB)",
                     "concept type", "description"],
            value=_library_rows(), interactive=False, wrap=True)
        with gr.Row():
            delete_name = gr.Textbox(label="Mod name to delete (include its folder, e.g. characters/tanya)",
                                     scale=2)
            delete_btn = gr.Button("Delete", variant="stop")
        delete_status = gr.Textbox(label="", interactive=False, show_label=False)
        gr.Markdown(
            "Mods extracted purely from several still images (no video source) used to be "
            "wrongly saved as `video` kind if more than one image was stacked together -- the "
            "button below rescans every saved mod's own extraction record and corrects it in "
            "place (the latent data itself is untouched, only the `kind` label). Safe to run "
            "anytime, including on mods that are already correct. Covers every subfolder too.")
        with gr.Row():
            fix_btn = gr.Button("Fix classification (image vs video)")
            fix_status = gr.Markdown("")

        gr.Markdown(
            "**Rename, move, or edit a mod's description.** Pick a mod, click Load, edit either "
            "field, then Save -- the latent data itself is never touched, only the "
            "name/description. Typing a plain name keeps the mod in its current folder; typing a "
            "path (`characters/tanya`) moves it there, creating the folder if needed, and a "
            "leading `/` moves it back to the main folder. "
            "Both fields are plain editable text boxes, so you can also just click into either one, "
            "select the text (e.g. double/triple-click, or Ctrl+A), and copy it (Ctrl+C) to reuse "
            "elsewhere -- no separate copy button needed.")
        with gr.Row():
            edit_name_dd = gr.Dropdown(label="Mod to edit", choices=_library_mod_names(), scale=2)
            edit_load_btn = gr.Button("Load")
        with gr.Row():
            edit_name_field = gr.Textbox(label="Name (optionally with a folder path)")
            edit_description_field = gr.Textbox(label="Description", lines=2)
        edit_save_btn = gr.Button("Save changes", variant="primary")
        edit_status = gr.Textbox(label="", interactive=False, show_label=False)

        # ── wiring (all components above already exist) ──
        def _names_keeping(folder, current):
            """Mod names for the chosen folder, with the currently-selected
            one force-included even if it lives elsewhere -- otherwise
            switching folders would leave a stale value Gradio rejects."""
            names = _library_mod_names(folder)
            if current and current not in names:
                names = names + [current]
            return names

        def do_refresh(folder, current):
            return (_library_rows(folder),
                    gr.update(choices=_folder_choices(), value=folder),
                    gr.update(choices=_names_keeping(folder, current), value=current or None))

        refresh_btn.click(fn=do_refresh, inputs=[library_folder_dd, edit_name_dd],
                          outputs=[table, library_folder_dd, edit_name_dd], queue=False)
        library_folder_dd.change(fn=do_refresh, inputs=[library_folder_dd, edit_name_dd],
                                 outputs=[table, library_folder_dd, edit_name_dd], queue=False)

        def do_delete(name, folder):
            if not name:
                return _library_rows(folder), gr.update(choices=_library_mod_names(folder)), "Enter a mod name first."
            ok = storage.delete_refmod(name)
            return (_library_rows(folder), gr.update(choices=_library_mod_names(folder)),
                   (f"Deleted '{name}'." if ok else f"No mod named '{name}' found."))

        delete_btn.click(fn=do_delete, inputs=[delete_name, library_folder_dd],
                         outputs=[table, edit_name_dd, delete_status], queue=False)

        def do_fix(folder):
            fixed, checked = storage.reclassify_all_mods()
            msg = (f"Checked {checked} mod(s), fixed {fixed}." if fixed else
                  f"Checked {checked} mod(s), all already correctly classified.")
            return _library_rows(folder), gr.update(choices=_library_mod_names(folder)), msg

        fix_btn.click(fn=do_fix, inputs=[library_folder_dd],
                      outputs=[table, edit_name_dd, fix_status], queue=False)

        def do_load_for_edit(name):
            if not name:
                return "", "", "Pick a mod first."
            meta = storage.read_refmod_meta(storage.mod_path(name))
            if meta is None:
                return "", "", f"No mod named '{name}' found."
            # Show the full folder-relative path, not the metadata's bare
            # "name" field, so editing it can move the mod (and so a plain
            # save round-trips without silently relocating anything).
            return name, meta.get("description", "") or "", ""

        edit_load_btn.click(fn=do_load_for_edit, inputs=[edit_name_dd],
                            outputs=[edit_name_field, edit_description_field, edit_status], queue=False)

        def do_save_edit(old_name, new_name, new_description, folder):
            if not old_name:
                return _library_rows(folder), gr.update(), gr.update(), "Pick a mod first (use Load)."
            try:
                final_name = storage.rename_and_update_mod(old_name, new_name=new_name,
                                                            new_description=new_description)
            except Exception as e:
                return _library_rows(folder), gr.update(), gr.update(), f"Could not save: {e!r}"
            msg = f"Saved as '{final_name}'." if final_name != old_name else "Saved."
            names = _library_mod_names(folder)
            return (_library_rows(folder), gr.update(choices=_folder_choices()),
                    gr.update(choices=names, value=final_name if final_name in names else None), msg)

        edit_save_btn.click(fn=do_save_edit,
                            inputs=[edit_name_dd, edit_name_field, edit_description_field, library_folder_dd],
                            outputs=[table, library_folder_dd, edit_name_dd, edit_status], queue=False)

        gr.Markdown(
            "**Build prompt hint.** The `keyword - description` field you set at extraction is "
            "never read by the model automatically -- there's no image-embedding channel on H3's "
            "Ref2VA path to hang an automatic clue off of, so a mod file's description only reaches "
            "the model if you type it into your prompt yourself. This builds that string for you "
            "from one or more saved mods (`concept_type: description; concept_type: description...`) "
            "so you can copy it into your prompt instead of retyping it by hand -- mirrors the "
            "ComfyUI pack's own \"prompt hint\" loader output.")
        with gr.Row():
            hint_names = gr.Textbox(label="Mod name(s), comma-separated, in the order you want them combined",
                                    scale=2)
            hint_btn = gr.Button("Build Prompt Hint")
        hint_output = gr.Textbox(label="Prompt hint -- copy this into your prompt", interactive=False, lines=2)

        def do_build_hint(names_str):
            names = [n.strip() for n in (names_str or "").split(",") if n.strip()]
            if not names:
                return "Enter at least one mod name."
            metas = []
            for n in names:
                meta = storage.read_refmod_meta(storage.mod_path(n))
                if meta is None:
                    return f"No mod named '{n}' found."
                metas.append(meta)
            hint = core.build_prompt_hint(metas)
            return hint or "(none of the selected mod(s) have a description set -- nothing to hint)"

        hint_btn.click(fn=do_build_hint, inputs=[hint_names], outputs=[hint_output], queue=False)
        return table

    # ── Generate ────────────────────────────────────────────────────────

    def _build_generate_section(self, api_session, model_dd):
        gr.Markdown(
            "# ⚠️ Prefer the **Media Generator** tab for actual generation\n"
            "**It has far more options (resolution categories, attention mode, memory profile, "
            "output filename, and everything else Wan2GP's main form offers) -- and your RefMods "
            "are available there too, under LoRAs → MiniMax H3 RefMods (inline).** This panel below "
            "is kept as a simpler fallback with only a subset of the fields.")
        gr.Markdown("### Generate with RefMods\n"
                    "Covers the fields you're most likely to tune here: prompt, resolution, frame "
                    "count, steps, sampler, reference-image budget, LoRAs, step-skipping "
                    "accelerators, sliding window, and sol-attn sparsity, plus up to "
                    f"{IMAGE_ROWS} image + {VIDEO_ROWS} video RefMods (MiniMax H3 Ref2VA's own "
                    "native caps). Anything else keeps whatever you last set on the main "
                    "**Media Generator** tab for this model (use *Sync from the main form* below), "
                    "or that model's own factory defaults otherwise -- so no setting is ever left "
                    "unset, even ones without a widget here.")
        synced = gr.State({})
        with gr.Row():
            sync_btn = gr.Button("⟲ Sync from the main form (copies every current setting)")
            sync_status = gr.Markdown("*Not synced yet -- using this model's factory defaults.*")

        with gr.Row():
            prompt = gr.Textbox(label="Prompt", lines=4, scale=3)
            with gr.Column(scale=1):
                resolution = gr.Textbox(label="Resolution (WxH)", value="1280x720")
                video_length = gr.Slider(107, 737, value=124, step=17, label="Number of frames")
                seed = gr.Number(label="Seed (-1 = random)", value=-1, precision=0)
                repeat_generation = gr.Slider(1, 25, value=1, step=1, label="Videos per prompt")

        with gr.Row():
            num_inference_steps = gr.Slider(1, 100, value=20, step=1, label="Number of inference steps")
            flow_shift = gr.Slider(0.0, 25.0, value=12.0, step=0.1, label="Flow shift")
            sample_solver = gr.Dropdown(label="Sampler solver / scheduler", choices=SAMPLE_SOLVER_CHOICES,
                                        value="euler")
            image_refs_relative_size = gr.Slider(50, 400, value=100, step=1,
                                                 label="Reference image budget (% of output pixels)",
                                                 info="Higher = more reference detail kept, slower.")

        mod_rows = self._build_mod_picker_rows()

        with gr.Accordion("Advanced Mode", open=False):
            with gr.Tab("LoRAs"):
                lora_choices = gr.State([])
                activated_loras = gr.Dropdown(label="Activated LoRAs", choices=[], multiselect=True, value=[])
                loras_multipliers = gr.Textbox(
                    label="LoRAs multipliers (1.0 by default) separated by spaces or line breaks", value="")
                refresh_loras_btn = gr.Button("Refresh LoRA list")

            with gr.Tab("Steps Skipping"):
                skip_steps_cache_type = gr.Dropdown(label="Skip steps cache type", choices=STEPS_SKIPPING_CHOICES,
                                                    value="")
                skip_steps_multiplier = gr.Dropdown(label="First Block Cache threshold",
                                                    choices=FIRST_BLOCK_CACHE_STRENGTHS, value=0.08,
                                                    visible=False)
                skip_steps_start_step_perc = gr.Slider(0, 100, value=25, step=1,
                                                       label="Skip steps starting moment (% of generation)")
                skip_steps_cache_type.change(
                    fn=lambda t: gr.update(visible=t == "first_block"),
                    inputs=[skip_steps_cache_type], outputs=[skip_steps_multiplier], queue=False)

            with gr.Tab("Sliding Window"):
                gr.Markdown("Used automatically once **Number of frames** needs more than one window.")
                sliding_window_size = gr.Slider(124, 481, value=362, step=17, label="Sliding window size (frames)")
                sliding_window_overlap = gr.Slider(1, 120, value=18, step=17, label="Sliding window overlap (frames)")

            with gr.Tab("Attention"):
                override_attention = gr.Dropdown(
                    label="Override attention mode", value="",
                    choices=[("Auto (recommended)", ""), ("Sol-Attn (sparse)", "sol")],
                    allow_custom_value=True,
                    info="Leave on Auto unless you know a specific backend is installed.")
                attention_sparsity = gr.Slider(
                    0.0, 4.0, value=1.3, step=0.05, label="Sol-Attn Start Tau",
                    info="Only used when Sol-Attn is selected above. Higher = sparser/faster, "
                         "lower = denser/more faithful. End Tau is fixed at 0.8.")

        generate_btn = gr.Button("Generate", variant="primary")
        output_video = gr.Video(label="Output")
        gen_status = gr.Textbox(label="Status", interactive=False, lines=3)

        def do_sync(state, model_type):
            settings = dict(self.get_current_model_settings(state) or {})
            note = ("*Synced from the main form.*" if settings else
                   "*Main form has no settings for the current model yet -- using factory defaults.*")
            return (settings, note, settings.get("prompt", ""), settings.get("resolution", "1280x720"),
                   settings.get("video_length", 124), settings.get("seed", -1),
                   settings.get("repeat_generation", 1), settings.get("num_inference_steps", 20),
                   settings.get("flow_shift", 12.0), settings.get("sample_solver", "euler"),
                   settings.get("image_refs_relative_size", 100),
                   settings.get("activated_loras", []), settings.get("loras_multipliers", ""),
                   settings.get("skip_steps_cache_type", ""), settings.get("skip_steps_multiplier", 0.08),
                   settings.get("skip_steps_start_step_perc", 25),
                   settings.get("sliding_window_size", 362), settings.get("sliding_window_overlap", 18),
                   settings.get("override_attention", ""), settings.get("attention_sparsity", 1.3))

        def do_refresh_loras(model_type):
            choices = _lora_choices(api_session, model_type)
            return choices, gr.update(choices=choices)

        def do_generate(model_type, synced_settings, prompt, resolution, video_length, seed, repeat_generation,
                        num_inference_steps, flow_shift, sample_solver, image_refs_relative_size,
                        activated_loras, loras_multipliers,
                        skip_steps_cache_type, skip_steps_multiplier, skip_steps_start_step_perc,
                        sliding_window_size, sliding_window_overlap,
                        override_attention, attention_sparsity, *row_values):
            if not model_type:
                raise gr.Error("Pick a MiniMax H3 Ref2VA model above first.")
            rows = []
            n_rows = IMAGE_ROWS + VIDEO_ROWS + AUDIO_ROWS
            for i in range(n_rows):
                mdd, strength, influence = (row_values[i * 3], row_values[i * 3 + 1],
                                            row_values[i * 3 + 2])
                if mdd and mdd != NONE_CHOICE and strength > 0:
                    rows.append({"mod": mdd, "strength": float(strength),
                                 "influence_pct": float(influence)})
            extra = list(row_values[n_rows * 3:])
            state_payload = {"rows": rows, "retention": 1.0, "scramble_seed": -1, "curve": None,
                             **_panel_options(extra)}

            overrides = dict(synced_settings or {})
            overrides.update({
                "prompt": prompt, "resolution": resolution, "video_length": int(video_length),
                "seed": int(seed), "repeat_generation": int(repeat_generation),
                "num_inference_steps": int(num_inference_steps), "flow_shift": float(flow_shift),
                "sample_solver": sample_solver, "image_refs_relative_size": int(image_refs_relative_size),
                "activated_loras": list(activated_loras or []), "loras_multipliers": loras_multipliers or "",
                "skip_steps_cache_type": skip_steps_cache_type, "skip_steps_multiplier": float(skip_steps_multiplier),
                "skip_steps_start_step_perc": int(skip_steps_start_step_perc),
                "sliding_window_size": int(sliding_window_size), "sliding_window_overlap": int(sliding_window_overlap),
                "override_attention": override_attention, "attention_sparsity": float(attention_sparsity),
                "custom_settings": {SETTING_GENERATE: json.dumps(state_payload)},
            })

            log = {"lines": []}

            class GenCallbacks:
                def on_status(self, status):
                    if status:
                        log["lines"].append(str(status))

                def on_progress(self, update):
                    pass

            try:
                result = self._submit(api_session, model_type, overrides, GenCallbacks())
            except Exception as e:
                return gr.update(), f"Generation task failed to run: {e!r}"
            tail = "\n".join(log["lines"][-6:])
            if result.success and result.generated_files:
                return result.generated_files[0], tail or "Done."
            if result.cancelled:
                return gr.update(), ((tail + "\nCancelled.") if tail else "Cancelled.")
            errors = list(result.errors or [])
            return gr.update(), (tail + "\n" if tail else "") + str(errors[0] if errors else "No output produced.")

        sync_btn.click(
            fn=do_sync, inputs=[self.state, model_dd],
            outputs=[synced, sync_status, prompt, resolution, video_length, seed, repeat_generation,
                    num_inference_steps, flow_shift, sample_solver, image_refs_relative_size,
                    activated_loras, loras_multipliers,
                    skip_steps_cache_type, skip_steps_multiplier, skip_steps_start_step_perc,
                    sliding_window_size, sliding_window_overlap, override_attention, attention_sparsity],
            queue=False,
        )
        refresh_loras_btn.click(fn=do_refresh_loras, inputs=[model_dd], outputs=[lora_choices, activated_loras],
                               queue=False)
        flat_rows = [c for row in mod_rows for c in row]
        generate_btn.click(
            fn=do_generate,
            inputs=[model_dd, synced, prompt, resolution, video_length, seed, repeat_generation,
                   num_inference_steps, flow_shift, sample_solver, image_refs_relative_size,
                   activated_loras, loras_multipliers,
                   skip_steps_cache_type, skip_steps_multiplier, skip_steps_start_step_perc,
                   sliding_window_size, sliding_window_overlap, override_attention, attention_sparsity] + flat_rows,
            outputs=[output_video, gen_status],
            queue=False,
        )

    # ── Tab assembly ────────────────────────────────────────────────────

    def create_ui(self, api_session):
        with gr.Column() as root:
            if self._patch_error:
                gr.Markdown(f"⚠️ **RefMods could not hook into MiniMax H3**: {self._patch_error}")
            gr.Markdown(f"## {PlugIn_Name}\n"
                       "No-training reference mods for MiniMax H3. See the README bundled "
                       "with this plugin for how the mechanism works and its current limitations.")
            model_choices = _model_choices(api_session)
            model_dd = gr.Dropdown(
                label="MiniMax H3 model (used for Extract and Generate below)",
                choices=model_choices, value=_default_model_choice(model_choices),
                info="Whose VAE encodes the reference. All MiniMax H3 models share one VAE "
                     "encoder, so the mod comes out the same either way -- pick whichever you "
                     "already have loaded to avoid a model swap. The image models (H3-Image, "
                     "P-H3-Image) have no audio VAE and cannot extract an audio mod.")
            with gr.Row():
                refresh_models_btn = gr.Button("Refresh model list", size="sm")
                diagnose_btn = gr.Button("Check setup for this model", size="sm")
            diagnose_status = gr.Markdown("")
            refresh_models_btn.click(fn=lambda: gr.update(choices=_model_choices(api_session)),
                                     outputs=[model_dd], queue=False)
            diagnose_btn.click(fn=lambda mt: _diagnose(api_session, mt, self._patch_error),
                              inputs=[model_dd], outputs=[diagnose_status], queue=False)

            with gr.Tabs():
                with gr.Tab("Extract"):
                    self._build_extract_section(api_session, model_dd)
                with gr.Tab("Library"):
                    self._build_library_section()
                with gr.Tab("Generate"):
                    self._build_generate_section(api_session, model_dd)
        return root
