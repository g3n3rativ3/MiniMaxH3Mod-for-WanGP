"""
patches.py -- wires the RefMod mechanism into Wan2GP's MiniMax H3 pipeline.

Why monkeypatching, and why *these* three methods
---------------------------------------------------
Wan2GP's own reference-conditioning code (models/minimax_h3/pipeline.py) builds
two parallel lists inside ``MiniMaxH3Pipeline.generate()``: ``refs`` (kind /
shape metadata) and ``visual_latents`` (the actual VAE latents). Both are
local variables assembled by ``_add_image_reference`` / ``_add_video_reference``
and are only "closed off" into the packed conditioning right before sampling
starts. A plugin living outside wgp.py's source tree cannot reach into those
locals -- so instead of re-implementing (and fatally risking drifting out of
sync with) the ~300-line ``generate()`` method, this module:

1. Wraps ``_add_image_reference`` / ``_add_video_reference`` so that, when
   handed one of our own lightweight sentinel objects instead of a real
   image/video tensor, they append the *precomputed* RefMod latent straight
   into ``refs`` / ``visual_latents`` -- skipping the pixel resize + VAE
   encode, but otherwise going through the exact same, unmodified code path
   a live reference would. This is the entire point of a "RefMod": skip the
   repeated encode, not the model's own attention mechanism.

2. Wraps ``generate()`` itself so that, right before calling the original,
   it reads a small JSON blob out of the ``custom_settings`` dict (Wan2GP's
   existing generic per-model settings channel, already plumbed end to end
   from a submitted task to ``pipeline.generate(**kwargs)``) and turns it
   into sentinel objects appended to ``input_ref_images`` / ``input_frames``
   / ``input_frames2`` -- the same public parameters a live reference would
   use. This means RefMods work even when the user supplies *no* live
   reference at all, which is the main point of the feature.

3. The same ``generate()`` wrapper also recognizes a second, distinct
   ``custom_settings`` key that means "this call is a RefMod *extraction*
   job, not a real render": it runs the VAE encode + optional compression
   directly (a few seconds of work), saves the .safetensors file, and
   returns ``None`` immediately -- the same graceful no-output outcome
   Wan2GP already produces when a user aborts a generation, so nothing
   downstream needs to change to handle it.

4. Declares our two ``custom_settings`` ids on MiniMax H3's model
   definition (see ``_install_model_def_patch`` below). This one is not
   optional: Wan2GP validates *every* submitted task's ``custom_settings``
   against the ids the target model declares, and silently drops anything
   else -- so without this, points 2 and 3 above would never actually see
   our payload, with no error anywhere to explain why.

None of this touches Wan2GP's own files on disk; it is applied at import
time to the already-loaded ``MiniMaxH3Pipeline`` class, and is idempotent
(safe to call ``install_patches()`` more than once).
"""

from __future__ import annotations

import collections
import functools
import json
import os
import random
import sys
import traceback
import weakref
from typing import Optional

import torch

from . import core, storage

SETTING_GENERATE = "h3_refmod_state"     # custom_settings key: mods to inject into a real render
SETTING_EXTRACT = "h3_refmod_extract"    # legacy custom_settings key, still read for queued tasks
EXTRACT_WRAPPER_KEY = "__h3refmod_extract__"  # extraction spec carried inside SETTING_GENERATE
_CUSTOM_SETTINGS_MAX = 5                 # Wan2GP's own CUSTOM_SETTINGS_MAX (wgp.py / shared/extra_settings.py)
STASH_KEY = "_h3refmod_selection"        # key inside the session `state` dict for the inline panel
FPS_ASSUMED_FOR_DURATION_ESTIMATE = 24   # matches plugin.py's own constant of the same name --
                                         # MiniMax H3's own default fps, used only to turn a
                                         # latent frame count into an estimated-seconds figure
                                         # for status messages.
AUDIO_LATENTS_PER_SECOND = 40            # matches plugin.py's own constant of the same name --
                                         # MiniMax H3's own audio VAE encoder downsamples by
                                         # 800x at 32kHz = 40 latents/s exactly (see
                                         # components/audio_autoencoder.py's own docstring).

_PATCH_MARKER = "_h3refmod_plugin_patched"


def is_minimax_h3_ref2va(model_type, get_base_model_type_fn=None) -> bool:
    """True if ``model_type`` -- which may be an arbitrary finetune name,
    not necessarily prefixed with "minimax_h3_ref2va" -- is actually a
    MiniMax H3 Ref2VA-family model once resolved to its true underlying
    architecture.

    A finetune's model_type identifier is an arbitrary string chosen at
    finetune-creation time (often derived from a checkpoint filename or a
    display name the user typed) and is *not* guaranteed to start with the
    base architecture's own name -- so a plain prefix check on model_type
    alone is unreliable and will silently misclassify some finetunes.
    ``get_base_model_type_fn`` (Wan2GP's own ``get_base_model_type``, when
    available) resolves to ``model_def["architecture"]`` instead, which
    always correctly reflects a finetune's true base regardless of how it
    was named. Falls back to a plain prefix check on ``model_type`` itself
    if the resolver isn't available (e.g. an older Wan2GP build without it)
    -- still correct for the common case where a finetune's own name does
    happen to start with the architecture name, just not for others.
    """
    model_type = str(model_type or "")
    if not model_type:
        return False
    if callable(get_base_model_type_fn):
        try:
            base = get_base_model_type_fn(model_type)
            if base:
                return str(base).startswith("minimax_h3_ref2va")
        except Exception:
            pass
    return model_type.startswith("minimax_h3_ref2va")


# RefMods on FL2VA (and finetunes built on it, such as VDN), and on the FL2VA
# ControlNet-Union model, which is FL2VA plus a control branch. See the
# "FL2VA support" section below for how mods reach a model that has no
# reference inputs of its own.
# Both can be turned off without editing code, for isolating a problem:
#   set H3REFMOD_FL2VA=0        -> mods only work on Ref2VA, as before v0.39
#   set H3REFMOD_CONTROLNET=0   -> FL2VA yes, the ControlNet model no
#   set H3REFMOD_P_H3_IMAGE=0   -> no mods on P-H3-Image
#   set H3REFMOD_H3_IMAGE=0     -> no mods on MiniMax-H3-Image
FL2VA_REFMODS = os.environ.get("H3REFMOD_FL2VA", "1").strip() not in ("0", "false", "off")
CONTROLNET_REFMODS = os.environ.get("H3REFMOD_CONTROLNET", "1").strip() not in ("0", "false", "off")

# P-H3-Image ("P-H3-Image 8-Step 20B", by Pruna AI): still images and edits on
# MiniMax H3's FL2VA transformer, with a Qwen3-VL-4B text encoder and a
# single-frame VAE *decoder*. Despite the name it is built with
# reference_mode=True (minimax_h3_handler.py), so mods take the ordinary
# Ref2VA route here -- not the FL2VA one, which exists precisely for models
# that have no reference inputs.
#
# Its VAE is a different checkpoint, but the same MiniMaxH3VideoVAE class and
# the same LATENTS_MEAN / LATENTS_STD: single_frame only sets
# decoder_patch_size_t, which the *encoder* never sees. So a mod extracted on
# a video H3 model is in the same latent space as one extracted here.
#
# WanGP v19.29 renamed P-H3-Image's architecture to "minimax_p_h3_image" and gave
# "minimax_h3_image" / "minimax_h3_image_pruned" to MiniMax's own H3-Image model,
# which is supported too (see H3_IMAGE_ARCHITECTURE below). The old name still
# means P-H3-Image on a WanGP without H3-Image.
def _wangp_has_h3_image() -> bool:
    """Whether this WanGP ships MiniMax-H3-Image, which is what decides whether
    the bare name "minimax_h3_image" means it or P-H3-Image.

    sys.modules is checked first and find_spec only as a fallback: find_spec
    searches the parent package's __path__ on the filesystem, which can fail
    even when the module is already imported, and a wrong answer here silently
    moves a model from one kill switch to the other."""
    if "models.minimax_h3.h3_image" in sys.modules:
        return True
    try:
        import importlib.util
        return importlib.util.find_spec("models.minimax_h3.h3_image") is not None
    except Exception:
        return False


# Both names are claimed unconditionally rather than picking one by probing for
# the h3_image module: "minimax_p_h3_image" is P-H3-Image on every WanGP that
# has it and matches nothing on any WanGP that does not, so claiming it costs
# nothing and does not leave support hanging on an import-time probe.
P_H3_IMAGE_ARCHITECTURES = ("minimax_p_h3_image", "minimax_h3_image")
P_H3_IMAGE_ARCHITECTURE = P_H3_IMAGE_ARCHITECTURES[0] if _wangp_has_h3_image() else P_H3_IMAGE_ARCHITECTURES[1]
P_H3_IMAGE_REFMODS = os.environ.get("H3REFMOD_P_H3_IMAGE", "1").strip() not in ("0", "false", "off")

# MiniMax-H3-Image ("minimax_h3_image", and "..._pruned" through startswith):
# MiniMax's own image model on the H3 architecture, 6 steps, no audio stream,
# a 2D ViT decoder, up to 16 reference images. Mods work on it and it needs no
# new route: like P-H3-Image it is built with reference_mode=True
# (minimax_h3_handler.py), so it takes the ordinary Ref2VA path.
#
# Its VAE is a different checkpoint but the same latent space, which is what
# makes a mod extracted on a video H3 model usable here: MiniMaxH3VideoVAE
# passes the same LATENTS_MEAN / LATENTS_STD whatever the decoder, and the
# image_decoder preset changes decoder keys only -- the *encoder* is untouched.
# MiniMax say the same of the released weights: the H3 encoder was frozen and
# only the decoder and post_quant_conv were fine-tuned, on H3's 24-channel
# latent format.
H3_IMAGE_ARCHITECTURE = "minimax_h3_image"
H3_IMAGE_REFMODS = os.environ.get("H3REFMOD_H3_IMAGE", "1").strip() not in ("0", "false", "off")


# Architecture prefixes, from models/minimax_h3/minimax_h3_handler.py:
# FL2VA_ARCHITECTURE / FL2VA_PRUNED_ARCHITECTURE = "minimax_h3_fl2va[_pruned]",
# CONTROL_ARCHITECTURE / CONTROL_PRUNED_ARCHITECTURE = "minimax_h3_control[_pruned]".
def _fl2va_family_prefixes():
    return ("minimax_h3_fl2va",) + (("minimax_h3_control",) if CONTROLNET_REFMODS else ())


def _refmod_capable_prefixes():
    # On a WanGP without H3-Image, P_H3_IMAGE_ARCHITECTURE and
    # H3_IMAGE_ARCHITECTURE are the same string and both mean P-H3-Image; the
    # duplicate is harmless. "minimax_h3_image" never matches
    # "minimax_p_h3_image", so the two stay distinct on a WanGP that has both.
    prefixes = _fl2va_family_prefixes() if FL2VA_REFMODS else ()
    if P_H3_IMAGE_REFMODS:
        # On a WanGP that has H3-Image, only the first name is P-H3-Image; on an
        # older one, only the second exists and means P-H3-Image. Claiming the
        # bare name here would also claim H3-Image, so it is added only when
        # this WanGP has no H3-Image to confuse it with.
        prefixes += ((P_H3_IMAGE_ARCHITECTURES[0],) if _wangp_has_h3_image()
                     else P_H3_IMAGE_ARCHITECTURES)
    if H3_IMAGE_REFMODS:
        prefixes += (H3_IMAGE_ARCHITECTURE,)
    return prefixes


def is_minimax_h3_refmod_capable(model_type, get_base_model_type_fn=None) -> bool:
    """Models RefMods can be used with: Ref2VA, plus FL2VA, its finetunes, the
    FL2VA ControlNet model and P-H3-Image. Resolves finetunes to their real
    architecture exactly as is_minimax_h3_ref2va does."""
    if is_minimax_h3_ref2va(model_type, get_base_model_type_fn):
        return True
    model_type = str(model_type or "")
    prefixes = _refmod_capable_prefixes()
    if not prefixes or not model_type:
        return False
    if callable(get_base_model_type_fn):
        try:
            base = get_base_model_type_fn(model_type)
            if base:
                return str(base).startswith(prefixes)
        except Exception:
            pass
    return model_type.startswith(prefixes)


class _RefModImageSentinel:
    """Stands in for a single-frame ("image kind") reference. Carries an
    already-encoded, already-weighted VAE latent [1, 24, 1, H, W]."""
    __slots__ = ("latent", "hide_ref", "enc", "influence")

    def __init__(self, latent: torch.Tensor):
        self.latent = latent
        self.hide_ref = False
        self.enc = None   # presentation payload: dict or None
        self.influence = None   # condition timestep, or None for the model's default

    @property
    def dtype(self):
        # Wan2GP's shared guide_to_float()/guide_to_dtype() helpers probe
        # `.dtype` to decide whether a reference is a uint8 control guide
        # that needs converting; reporting the latent's own (floating) dtype
        # makes them treat a sentinel as an already-float tensor and hand it
        # straight back untouched, instead of raising AttributeError.
        return self.latent.dtype


class _RefModVideoSentinel:
    """Stands in for a multi-frame ("video kind") reference. Carries an
    already-encoded, already-weighted VAE latent [1, 24, T, H, W].

    ``generate()`` touches ``input_frames``/``input_frames2`` more than once
    before ever reaching ``_add_video_reference`` (which is the only place
    that's patched to actually recognize this sentinel and use its latent):
    it runs every entry through ``_as_video()`` first (also patched, to pass
    a sentinel through untouched), then computes a total-duration budget
    check via ``sum(video.shape[1] for video in video_sources) / fps``. The
    ``.shape`` property below exists purely to survive *that* second access
    without crashing -- it's a plausible reconstructed pixel-space
    [C, T, H, W] shape derived from the latent's own dims (undoing the video
    VAE's causal 4:1 temporal compression and 16x spatial downsampling), not
    real pixel data (there is none for a RefMod)."""
    __slots__ = ("latent", "hide_ref", "enc", "influence")

    def __init__(self, latent: torch.Tensor):
        self.latent = latent
        self.hide_ref = False
        self.enc = None   # presentation payload: dict or None
        self.influence = None   # condition timestep, or None for the model's default

    @property
    def dtype(self):
        # See _RefModImageSentinel.dtype. This one matters in practice: on
        # image/single-frame output WanGP itself now folds the first
        # reference video into the image references with
        # guide_to_float(input_frames), which reads `.dtype` first.
        return self.latent.dtype

    @property
    def shape(self):
        t = self.latent.shape[2]
        t_px = (t - 1) * 4 + 1 if t > 1 else 1
        h_px = self.latent.shape[3] * 16
        w_px = self.latent.shape[4] * 16
        return (3, t_px, h_px, w_px)

    def __getitem__(self, key):
        """Support the one slicing shape Wan2GP applies to reference videos:
        ``video[:, :max_frames]``, used to share the 15s reference budget
        between several reference videos (only when "-" is in
        video_prompt_type). A RefMod carries a latent rather than pixels, so
        the pixel-frame count is converted back to latent frames -- undoing
        the video VAE's causal 4:1 temporal compression -- and a trimmed
        sentinel is returned. Any other indexing is refused loudly rather
        than silently returning something wrong."""
        if (isinstance(key, tuple) and len(key) == 2 and key[0] == slice(None)
                and isinstance(key[1], slice) and key[1].start in (None, 0) and key[1].step is None):
            stop_px = key[1].stop
            if stop_px is None:
                return self
            keep_t = max(1, (int(stop_px) - 1) // 4 + 1)
            if keep_t >= self.latent.shape[2]:
                return self
            trimmed = _RefModVideoSentinel(self.latent[:, :, :keep_t])
            trimmed.hide_ref = self.hide_ref
            return trimmed
        raise TypeError(f"_RefModVideoSentinel supports only [:, :n] slicing, got {key!r}")


class _RefModAudioSentinel:
    """Stands in for an audio-kind reference. Carries an already-encoded,
    already-weighted audio VAE latent [1, 32, 2, T] in ``.latent``.

    Newer Wan2GP builds route every audio reference through
    ``_prepare_audio_references(sources)`` (patched below) before
    ``_add_audio_reference`` ever sees it -- that function computes a
    duration budget up front (``torch.is_tensor(source)`` vs.
    ``sf.info(source).duration``) and can truncate whichever "waveform" it
    produces per source if the combined total exceeds 15s. A plain object
    fails the ``torch.is_tensor()`` check and would be treated as a file
    path (crashing), and even a real ``torch.Tensor`` subclass isn't safe
    here: the function's own truncation slicing on a real waveform doesn't
    reliably preserve a Tensor subclass or custom attributes across the
    op, which would silently detach ``.latent`` from the result. Patching
    ``_prepare_audio_references`` itself to recognize this sentinel by
    ``isinstance`` *before* any of its tensor-vs-path logic runs sidesteps
    both problems -- see install_patches() below."""
    __slots__ = ("latent", "hide_ref", "enc", "influence")

    def __init__(self, latent: torch.Tensor):
        self.latent = latent
        self.hide_ref = False
        self.enc = None   # presentation payload: dict or None
        self.influence = None   # condition timestep, or None for the model's default

    @property
    def dtype(self):
        # See _RefModImageSentinel.dtype.
        return self.latent.dtype


def _log(msg: str) -> None:
    print(f"[H3RefMod] {msg}")


# Which reference kwargs this Wan2GP build's generate() actually accepts.
# Older builds expose two native reference-video slots (input_frames,
# input_frames2) and two audio ones (audio_guide, audio_guide2); newer ones
# add a third of each (input_frames3 / "*", audio_guide3 / "D"). Filled in by
# install_patches() so injection uses whatever exists and falls back to
# direct injection for the rest.
_generate_params = set()


_STATE_ATTR = "_h3refmod_gen_state"

# The pipeline currently inside generate(). _resize_video is a module-level
# helper with no `self`, so this is how the video path reaches that call's
# bookkeeping. Generation is single-threaded per pipeline, so one slot is
# enough; it is only ever read, never trusted to exist.
#
# It holds a *weak* reference, and generate() clears it in a finally. Both
# matter: a plain reference here kept the whole H3 pipeline alive after the
# generation ended -- transformer, text encoder, VAEs, everything -- so when
# WanGP released the model its ~20 GiB of pinned RAM could not be given back,
# and loading the next model hit the reserved-RAM ceiling and failed with a
# CUDA out-of-memory. The weakref is the belt: even if some path ever skipped
# the finally, nothing here can keep a model in memory again.
_ACTIVE = {"pipeline": None}


def _set_active_pipeline(pipeline_self):
    """Make this pipeline reachable from the module-level helpers, weakly.
    Returns the previous value so the caller can restore it -- generate() can
    nest (phase-2 refinement calls back into it), and an inner call must not
    leave the outer one without its pipeline."""
    previous = _ACTIVE.get("pipeline")
    try:
        _ACTIVE["pipeline"] = weakref.ref(pipeline_self)
    except TypeError:   # not weak-referenceable (no __weakref__ slot)
        _ACTIVE["pipeline"] = None
    return previous


def _active_pipeline():
    ref = _ACTIVE.get("pipeline")
    if ref is None:
        return None
    try:
        return ref()
    except TypeError:   # a plain object from an older build of this module
        return ref

# Wan2GP's own native reference caps, enforced inline in generate() between
# the reference-building loop and the point where `refs` is read. They are a
# UI/product limit, not an architectural one: MiniMax H3 uses RoPE positions
# computed at runtime, an unbounded reference loop, and free-running
# <Picture N> labels, and the ComfyUI community verified 15 image refs
# working. RefMods are kept out of this check -- live references are not.
_NATIVE_CAP_TOTAL, _NATIVE_CAP_IMAGE, _NATIVE_CAP_VIDEO, _NATIVE_CAP_AUDIO = 12, 9, 3, 3


def _reset_gen_state(pipeline_self) -> dict:
    """Fresh per-generate() bookkeeping. Called at the top of every
    patched generate() call (each sliding window is its own call)."""
    state = {
        "phase": 1,               # 1 until the first _prepare_condition_rows, then 2
        "refs": None,             # phase-1 `refs` list object
        "refs2": None,            # phase-2 `phase_2_refs` list object
        "hidden": [],             # [(position_among_visible_refs, entry)] -- phase 1 only
        "overflow_visual": [],    # [(latent, entry)] video mods past the 2 native kwargs
        "overflow_audio": [],     # [(latent, entry)] audio mods past the 2 native kwargs
        "phase2_overflow_done": False,
    }
    setattr(pipeline_self, _STATE_ATTR, state)
    return state


def _gen_state(pipeline_self) -> dict:
    state = getattr(pipeline_self, _STATE_ATTR, None)
    return state if isinstance(state, dict) else _reset_gen_state(pipeline_self)


def _clear_gen_state(pipeline_self) -> None:
    """Drop this call's bookkeeping once generate() has returned. It lives on
    the pipeline, so it cannot keep the pipeline itself alive -- but it holds
    RefMod latents (the overflow lists) and the pipeline's own `refs` lists,
    and there is no reason for either to survive the generation."""
    try:
        delattr(pipeline_self, _STATE_ATTR)
    except AttributeError:
        pass
    except Exception:
        try:
            setattr(pipeline_self, _STATE_ATTR, None)
        except Exception:
            pass


def _place_refmod_ref(pipeline_self, sentinel, refs, entry) -> None:
    """Place one RefMod's `refs` entry. The matching latent has already been
    appended by the caller, in natural order.

    Phase 1: if this sentinel was marked `hide_ref` by _inject_refmods (it
    would push Wan2GP's inline cap check over 12/9/2/2), record where it
    belongs instead of appending -- _restore_hidden_refs puts it back at that
    exact position right after the check. Everything else is appended now.

    Phase 2 (the latent-upscaler refinement pass): always append. There is
    no cap check there, and phase 2 aligns its refs with phase 1's *by
    position* (`zip(phase_2_refs, visual_refs)` copies each `kind` across),
    so both phases must end up in the same natural order -- which is why
    hidden entries are restored in place rather than appended at the end."""
    # Ride the influence in the entry itself: _prepared_references and the
    # layout signature both read named keys only, so an extra one is ignored,
    # and this keeps the value with its reference instead of in a parallel
    # index that could drift out of order.
    entry = _with_influence(sentinel, entry)
    state = _gen_state(pipeline_self)
    if state["phase"] == 1:
        state["refs"] = refs
        if getattr(sentinel, "hide_ref", False):
            state["hidden"].append((len(refs), entry))
            return
    else:
        state["refs2"] = refs
    refs.append(entry)


def _note_refs(pipeline_self, refs) -> None:
    """Remember the refs list object seen by a *live* (non-RefMod) reference
    too -- needed when every RefMod is overflow and none of them passes
    through _add_*_reference itself."""
    state = _gen_state(pipeline_self)
    state["refs" if state["phase"] == 1 else "refs2"] = refs


def _restore_hidden_refs(pipeline_self, visual_latents, audio_latents) -> None:
    """Called from _prepare_condition_rows. On the first call of a generate()
    (end of phase 1, just past the cap check), reinsert hidden entries at
    their original positions and append overflow mods. On a later call
    (phase 2), append overflow *video* mods once more, since phase 2 only
    re-adds input_ref_images and the two native video kwargs."""
    state = _gen_state(pipeline_self)
    if state["phase"] == 1:
        state["phase"] = 2
        refs = state["refs"]
        pending = len(state["hidden"]) + len(state["overflow_visual"]) + len(state["overflow_audio"])
        if not pending:
            return
        if refs is None:
            _log(f"could not place {pending} RefMod reference(s): generate() never exposed its "
                 f"reference list. Generation continues without them.")
            return
        # Positions were recorded among *visible* refs; each earlier insertion
        # shifts later ones by one, hence `+ i`.
        for i, (pos, entry) in enumerate(state["hidden"]):
            refs.insert(pos + i, entry)
        for latent, entry in state["overflow_visual"]:
            visual_latents.append(latent)
            refs.append(entry)
        for latent, entry in state["overflow_audio"]:
            audio_latents.append(latent)
            refs.append(entry)
        if state["hidden"] or state["overflow_visual"] or state["overflow_audio"]:
            _log(f"placed {len(state['hidden'])} RefMod ref(s) past Wan2GP's 12/9/2/2 reference "
                 f"check, plus {len(state['overflow_visual'])} video / "
                 f"{len(state['overflow_audio'])} audio beyond its two native slots each")
    elif not state["phase2_overflow_done"] and state["overflow_visual"]:
        state["phase2_overflow_done"] = True
        refs2 = state["refs2"]
        if refs2 is None:
            return
        for latent, entry in state["overflow_visual"]:
            visual_latents.append(latent)
            refs2.append(dict(entry))


# ═══════════════════════════════════════════════════════════════════════════
# Installation
# ═══════════════════════════════════════════════════════════════════════════

_MODEL_DEF_PATCH_MARKER = "_h3refmod_model_def_patched"


def _count_refmod_visual_refs(state_json: str) -> int:
    """How many "visual reference" slots the RefMods named in a
    SETTING_GENERATE payload will occupy once injected -- mirrors
    _inject_refmods()'s own counting exactly: an image-kind mod contributes
    one slot per stacked frame times its copies (each frame becomes its own
    image reference, see core.H3RefMod's docstring), a video-kind mod
    contributes exactly one slot regardless of copies (copies repeats its
    frames within that one slot, doesn't spawn extra ones). Metadata-only
    (no tensor loading) since this only needs kind/latent_t."""
    try:
        state = json.loads(state_json)
    except Exception:
        return 0
    total = 0
    for row in state.get("rows") or []:
        name = row.get("mod")
        strength = float(row.get("strength", 1.0) or 0)
        if not name or strength <= 0:
            continue
        copies = max(1, min(10, int(row.get("copies", 1))))
        meta = storage.read_refmod_meta(storage.mod_path(name))
        if meta is None:
            continue
        kind = meta.get("kind", "image")
        if kind == "image":
            total += max(1, int(meta.get("latent_t", 1))) * copies
        elif kind == "video":
            total += 1
        # "audio" kind mods don't count as visual references at all -- they
        # go into audio_guide/audio_guide2, not input_ref_images/input_frames.
    return total



_VALIDATE_PATCH_MARKER = "_h3refmod_validate_patched"
_INSUFFICIENT_VISUAL_MARKER = "at least as many reference images and videos as audio references"


def _install_model_def_patch() -> None:
    """Declare our two custom_settings IDs on MiniMax H3's model definition.

    Without this, Wan2GP's own task-submission validation
    (``collect_custom_settings_from_inputs``, called from ``validate_settings``
    for *every* task, including ones submitted through the API/plugin path)
    only keeps ``custom_settings`` entries whose id is declared in the
    model's own ``model_def["custom_settings"]`` list -- anything else is
    silently replaced with ``None`` before the task ever reaches
    ``pipeline.generate()``. MiniMax H3 doesn't declare any custom settings
    of its own, so without this patch our RefMod payload never survives the
    trip from a submitted task to ``generate()``'s ``kwargs`` (it *looks*
    like it worked -- no error anywhere -- generate() just silently runs a
    completely normal render instead of seeing our payload).

    This adds two plain "text" custom settings (ids ``h3_refmod_state`` /
    ``h3_refmod_extract``, matching the SETTING_GENERATE / SETTING_EXTRACT
    keys above) to MiniMax H3 Ref2VA's model definition. They will show up
    as two extra (normally empty) text boxes under "Custom Settings" on
    Wan2GP's own Media Generator form for this model -- harmless, and not
    meant to be hand-edited there; this plugin's own Generate/Extract
    buttons fill them in on submission.
    """
    try:
        from models.minimax_h3 import minimax_h3_handler
    except Exception as e:
        _log(f"could not import minimax_h3_handler to declare custom settings ({e!r}); "
             f"RefMod extraction/injection will likely silently no-op instead of taking effect.")
        return

    FamilyHandler = minimax_h3_handler.family_handler
    if getattr(FamilyHandler, _MODEL_DEF_PATCH_MARKER, False):
        return

    _orig_query_model_def = FamilyHandler.query_model_def

    # ONE declared slot, not two, and only when one is actually free.
    #
    # Wan2GP keeps only the first CUSTOM_SETTINGS_MAX (5) custom settings of a
    # model -- get_model_custom_settings truncates with
    # `custom_settings[:MAX]` -- and between MiniMax H3's own settings (mask
    # denoising mode, audio refinement, the two excerpt positions, Veda full
    # attention layers) and the other H3 plugins, those five are often already
    # taken. A sixth declaration is not rejected, it is silently cut, and then
    # every RefMod selection is dropped on task submission.
    #
    # So the declaration is no longer what makes the payload survive: the
    # passthrough on collect_custom_settings_from_inputs does
    # (install_custom_settings_passthrough, below). The slot is claimed only
    # if one is spare, as a belt-and-braces second route on installs that have
    # room for it; otherwise it is left to the models and plugins that need
    # one. Extraction jobs travel inside this same key either way (see
    # EXTRACT_WRAPPER_KEY).
    extra_settings = [
        {"id": SETTING_GENERATE, "name": "H3RefModState",
         "label": "RefMods selection (managed by the MiniMax H3 RefMods plugin -- leave blank)",
         "type": "text", "default": ""},
    ]

    @staticmethod
    def patched_query_model_def(base_model_type, model_def):
        result = _orig_query_model_def(base_model_type, model_def)
        if isinstance(result, dict):
            existing = result.get("custom_settings")
            existing = list(existing) if isinstance(existing, list) else []
            existing_ids = {e.get("id") for e in existing if isinstance(e, dict)}
            wanted = [s for s in extra_settings if s["id"] not in existing_ids]
            if wanted and len(existing) + len(wanted) > _CUSTOM_SETTINGS_MAX:
                # No spare slot: taking one would push somebody else's setting
                # past the cap, and ours would be the one cut anyway.
                if not getattr(patched_query_model_def, "_noted", False):
                    patched_query_model_def._noted = True
                    _log(f"this model already declares {len(existing)} of Wan2GP's "
                         f"{_CUSTOM_SETTINGS_MAX} custom settings, so no slot is claimed for the "
                         f"RefMod payload; it travels through custom-settings validation instead. "
                         f"Nothing to do -- 'Check setup for this model' in the plugin tab "
                         f"confirms it.")
            else:
                result["custom_settings"] = existing + wanted
        return result

    FamilyHandler.query_model_def = patched_query_model_def
    setattr(FamilyHandler, _MODEL_DEF_PATCH_MARKER, True)
    _log("watching MiniMax H3's model definition, to claim a custom-settings slot for the "
         "RefMod payload if one is spare")


_PASSTHROUGH_MARKER = "_h3refmod_passthrough_installed"
_PASSTHROUGH_KEYS = (SETTING_GENERATE, SETTING_EXTRACT)


def install_custom_settings_passthrough(orig_collect, set_global):
    """Carry the RefMod payload through Wan2GP's custom-settings validation.

    ``collect_custom_settings_from_inputs`` rebuilds a task's
    ``custom_settings`` dict from the model's *declared* settings alone, and
    its callers assign the rebuilt dict straight back over
    ``inputs["custom_settings"]`` -- ``validate_settings`` (so
    ``process_prompt_and_add_tasks``), ``validate_edit`` and ``validate_task``
    all do. An undeclared key is therefore dropped before the task is ever
    queued, with no error anywhere: generate() simply runs an ordinary render.

    Declaring a setting is how this plugin used to survive that, but a model
    may declare at most CUSTOM_SETTINGS_MAX (5) and the rest are truncated
    away, so on an install with several MiniMax H3 plugins ours was the one
    cut. The payload is now carried through the rebuild instead: the original
    runs untouched and our own keys are copied back from the inputs
    afterwards. No slot is needed, nothing can be truncated, and no extra text
    box appears on Wan2GP's own form.

    Returns None on success, or a message saying what is wrong.
    """
    if not callable(orig_collect):
        return ("Wan2GP did not expose collect_custom_settings_from_inputs, so a RefMod selection "
                "cannot survive task submission. RefMods will be silently ignored.")
    if not callable(set_global):
        return ("Wan2GP did not expose set_wgp_global, so the custom-settings passthrough could "
                "not be installed. RefMods will be silently ignored.")
    if getattr(orig_collect, _PASSTHROUGH_MARKER, False):
        setattr(install_custom_settings_passthrough, _PASSTHROUGH_MARKER, True)
        return None

    @functools.wraps(orig_collect)
    def patched_collect(model_def, inputs, *args, **kwargs):
        parsed, error = orig_collect(model_def, inputs, *args, **kwargs)
        if error is not None:
            return parsed, error
        try:
            existing = inputs.get("custom_settings") if isinstance(inputs, dict) else None
            if isinstance(existing, dict):
                ours = {key: existing[key] for key in _PASSTHROUGH_KEYS
                        if existing.get(key) not in (None, "")}
                if ours:
                    parsed = dict(parsed or {})
                    parsed.update(ours)
        except Exception:
            _log("could not carry the RefMod payload through custom-settings validation; this "
                 "task would run without its mods:\n" + traceback.format_exc())
        return parsed, error

    setattr(patched_collect, _PASSTHROUGH_MARKER, True)
    refused = set_global("collect_custom_settings_from_inputs", patched_collect)
    if isinstance(refused, str) and refused.strip():
        return f"Wan2GP refused to install the custom-settings passthrough: {refused}"
    setattr(install_custom_settings_passthrough, _PASSTHROUGH_MARKER, True)
    return None

    if getattr(FamilyHandler, _VALIDATE_PATCH_MARKER, False):
        return
    _orig_validate = getattr(FamilyHandler, "validate_generative_settings", None)
    if _orig_validate is None:
        return

    @staticmethod
    def patched_validate_generative_settings(base_model_type, model_def, inputs):
        error = _orig_validate(base_model_type, model_def, inputs)
        # Wan2GP's own pre-flight check (called before pipeline.generate() ever
        # runs) only counts *native* image_refs/video_guide fields -- it has no
        # visibility into RefMods, which only turn into visual references much
        # later, inside our own generate() patch. Rather than re-implementing
        # every rule this function enforces (durations, per-type caps, control-
        # video-specific checks...), only step in for this one specific failure:
        # if RefMods would supply enough visual references to satisfy it, clear
        # it; every other check the original function performs is untouched.
        if error and _INSUFFICIENT_VISUAL_MARKER in error:
            custom_settings = inputs.get("custom_settings")
            state_json = custom_settings.get(SETTING_GENERATE) if isinstance(custom_settings, dict) else None
            if state_json:
                refmod_visual_count = _count_refmod_visual_refs(state_json)
                if refmod_visual_count > 0:
                    video_prompt_type = str(inputs.get("video_prompt_type") or "")
                    audio_prompt_type = str(inputs.get("audio_prompt_type") or "")
                    image_count = len(inputs.get("image_refs") or [])
                    video_count = (1 if "V" in video_prompt_type else 0) + (1 if "+" in video_prompt_type else 0)
                    audio_count = (1 if "A" in audio_prompt_type else 0) + (1 if "B" in audio_prompt_type else 0)
                    visual_count = image_count + video_count + refmod_visual_count
                    if audio_count <= visual_count:
                        _log(f"RefMods supply {refmod_visual_count} visual reference(s) -- "
                             f"clearing the native '{audio_count} audio vs "
                             f"{image_count + video_count} visual' pre-flight check "
                             f"({visual_count} visual once RefMods are counted).")
                        return None
        return error

    FamilyHandler.validate_generative_settings = patched_validate_generative_settings
    setattr(FamilyHandler, _VALIDATE_PATCH_MARKER, True)
    _log("patched validate_generative_settings so RefMods count as visual references "
         "against MiniMax H3's audio-reference pre-flight check")


def install_patches() -> Optional[str]:
    """Apply the monkeypatches. Returns None on success, or an error string
    (also printed) if Wan2GP's MiniMax H3 module could not be found -- e.g.
    a very different Wan2GP version. Safe to call more than once."""
    try:
        from models.minimax_h3 import pipeline as h3_pipeline
    except Exception as e:
        msg = (f"could not import models.minimax_h3.pipeline ({e!r}); this Wan2GP "
               f"install may not include MiniMax H3, or its layout has changed. "
               f"RefMod extraction/injection will not be available.")
        _log(msg)
        return msg

    _install_model_def_patch()

    Pipeline = h3_pipeline.MiniMaxH3Pipeline
    if getattr(Pipeline, _PATCH_MARKER, False):
        return None  # already patched (e.g. plugin reloaded)

    _orig_add_image_reference = Pipeline._add_image_reference
    _orig_add_video_reference = Pipeline._add_video_reference
    _orig_add_audio_reference = getattr(Pipeline, "_add_audio_reference", None)
    _orig_load_audio_reference = getattr(Pipeline, "_load_audio_reference", None)
    _orig_generate = Pipeline.generate
    try:
        import inspect as _inspect
        _generate_params.clear()
        _generate_params.update(_inspect.signature(_orig_generate).parameters)
    except Exception:
        pass
    _orig_as_video = getattr(h3_pipeline, "_as_video", None)

    @functools.wraps(_orig_add_image_reference)
    def patched_add_image_reference(self, image, target_width, target_height,
                                     image_refs_relative_size, presentation, visual_latents, refs,
                                     *args, **kwargs):
        if isinstance(image, _RefModImageSentinel):
            latent = (_fit_mod_to_phase_1(self, image.latent, target_width, target_height,
                                          image_refs_relative_size, "image", "image RefMod")
                      if _should_fit(self, target_width, target_height) else image.latent)
            _present_refmod(presentation, image)
            visual_latents.append(latent)
            _place_refmod_ref(self, image, refs,
                              {"kind": "image", "latent_h": latent.shape[-2], "latent_w": latent.shape[-1]})
            return
        if isinstance(image, _RefModVideoSentinel):
            # A video-kind RefMod arriving on the *image* reference path. This
            # plugin never puts one there -- something else moved it, e.g. the
            # MiniMax H3 Image Mode plugin, which folds reference videos into
            # reference images for single-frame (text-to-image) output, where a
            # moving reference has no meaning. Passing it through to the
            # original would crash in _to_pil ("int() argument must be ... not
            # '_RefModVideoSentinel'"), so use the clip's first frame as a
            # still image reference instead -- a valid single-frame latent, and
            # the closest thing to what was asked for.
            latent = (_fit_mod_to_phase_1(self, image.latent[:, :, :1], target_width, target_height,
                                          image_refs_relative_size, "image", "video RefMod (as still)")
                      if _should_fit(self, target_width, target_height) else image.latent[:, :, :1])
            image.enc = _enc_as_still(image.enc)  # one still latent -> "<Picture N>", not "<Video N>"
            _present_refmod(presentation, image)
            visual_latents.append(latent)
            _place_refmod_ref(self, image, refs,
                              {"kind": "image", "latent_h": latent.shape[-2], "latent_w": latent.shape[-1]})
            if not getattr(patched_add_image_reference, "_warned_video_as_image", False):
                patched_add_image_reference._warned_video_as_image = True
                _log("a video-kind RefMod was handed to the image-reference path (image/"
                     "single-frame output mode); using its first frame as a still reference.")
            return
        _note_refs(self, refs)
        return _orig_add_image_reference(self, image, target_width, target_height,
                                          image_refs_relative_size, presentation, visual_latents, refs,
                                          *args, **kwargs)

    @functools.wraps(_orig_add_video_reference)
    def patched_add_video_reference(self, video, soundtrack, fps, presentation, visual_latents, audio_latents, refs,
                                    *args, **kwargs):
        # WanGP v19.29 added latent= (Regenerate 2K IC: the phase-1 draft, already encoded, as phase 2's reference
        # video); it and any argument added later go through to WanGP unchanged.
        if isinstance(video, _RefModImageSentinel):
            # Symmetric guard: a still RefMod on the video path is simply a
            # one-frame clip, which is a valid video latent.
            latent = video.latent
            _present_refmod(presentation, video)
            visual_latents.append(latent)
            _place_refmod_ref(self, video, refs,
                              {"kind": "video", "latent_t": latent.shape[2],
                               "latent_h": latent.shape[-2], "latent_w": latent.shape[-1], "ref_audio_t": 0})
            return
        if isinstance(video, _RefModVideoSentinel):
            latent = video.latent
            _present_refmod(presentation, video)
            visual_latents.append(latent)
            _place_refmod_ref(self, video, refs,
                              {"kind": "video", "latent_t": latent.shape[2],
                               "latent_h": latent.shape[-2], "latent_w": latent.shape[-1], "ref_audio_t": 0})
            return
        _note_refs(self, refs)
        return _orig_add_video_reference(self, video, soundtrack, fps, presentation, visual_latents, audio_latents, refs,
                                         *args, **kwargs)

    if _orig_add_audio_reference is not None and _orig_load_audio_reference is not None:
        @functools.wraps(_orig_load_audio_reference)
        def patched_load_audio_reference(self, path):
            # generate() calls self._load_audio_reference(audio_guide) inline,
            # *before* _add_audio_reference (which is the only place that
            # recognizes a RefMod sentinel) ever sees it -- the original does a
            # real soundfile.read(path, ...), which would crash on a sentinel,
            # exactly the same problem _as_video patch solves for video.
            if isinstance(path, _RefModAudioSentinel):
                return path
            return _orig_load_audio_reference(self, path)
        Pipeline._load_audio_reference = patched_load_audio_reference

        @functools.wraps(_orig_add_audio_reference)
        def patched_add_audio_reference(self, waveform, presentation, audio_latents, refs):
            if isinstance(waveform, _RefModAudioSentinel):
                latent = waveform.latent
                _present_refmod(presentation, waveform)
                audio_latents.append(latent)
                _place_refmod_ref(self, waveform, refs,
                                  {"kind": "audio", "ref_audio_t": latent.shape[-1]})
                return
            _note_refs(self, refs)
            return _orig_add_audio_reference(self, waveform, presentation, audio_latents, refs)
        Pipeline._add_audio_reference = patched_add_audio_reference
    else:
        _log("could not find _add_audio_reference / _load_audio_reference on MiniMaxH3Pipeline "
             "to patch; audio-kind RefMods will not be available (image and video RefMods are "
             "unaffected). This Wan2GP build may not support direct audio references yet.")

    _orig_prepare_condition_rows = getattr(Pipeline, "_prepare_condition_rows", None)
    if _orig_prepare_condition_rows is not None:
        @functools.wraps(_orig_prepare_condition_rows)
        def patched_prepare_condition_rows(self, visual_latents, audio_latents, generator, *args, **kwargs):
            _restore_hidden_refs(self, visual_latents, audio_latents)   # Ref2VA route
            _append_fl2va_rows(self, visual_latents, audio_latents)     # FL2VA route
            # Influence: build each reference's condition rows at its own
            # timestep, and record the spans so the DiT is told the same. Both
            # halves live in _condition_influence; `keyframes` is the 4th
            # positional parameter of the original.
            if visual_latents:
                _INFLUENCE["spans"] = ()
            try:
                if args:
                    args = (_condition_influence(self, visual_latents, args[0]),) + tuple(args[1:])
                else:
                    kwargs["keyframes"] = _condition_influence(
                        self, visual_latents, kwargs.get("keyframes", ()))
            except Exception:
                _INFLUENCE["spans"] = ()
                _log("influence: could not set per-reference condition timesteps, so this pass "
                     "keeps the model's default. Strength is unaffected:\n" + traceback.format_exc())
            return _orig_prepare_condition_rows(self, visual_latents, audio_latents, generator, *args, **kwargs)
        Pipeline._prepare_condition_rows = patched_prepare_condition_rows
    else:
        _log("no _prepare_condition_rows found on MiniMaxH3Pipeline -- RefMod references will be "
             "added immediately instead of after Wan2GP's own reference-count check, so the "
             "native 9-image / 2-video / 2-audio caps will still apply to RefMods on this build.")

    _orig_prepare_audio_references = getattr(Pipeline, "_prepare_audio_references", None)
    if _orig_prepare_audio_references is not None:
        @functools.wraps(_orig_prepare_audio_references)
        def patched_prepare_audio_references(self, sources):
            # Newer Wan2GP builds route every audio reference through this
            # function *before* _add_audio_reference ever sees it. It computes
            # a shared 15s duration budget across all sources up front
            # (`torch.is_tensor(source)` vs. `sf.info(source).duration`, which
            # crashes on a plain sentinel object) and can truncate each
            # resulting "waveform" if the combined total goes over. A RefMod
            # sentinel is neither a real waveform tensor nor a file path, and
            # even if it were made a torch.Tensor subclass, the function's own
            # slicing on truncation isn't guaranteed to preserve a subclass or
            # a custom .latent attribute across the op -- so this replicates
            # the original function's exact duration/truncation logic, with a
            # dedicated isinstance-checked branch for our own sentinels that
            # operates on the real .latent tensor's own time axis instead,
            # and re-wraps the (possibly truncated) result back into a
            # sentinel so _add_audio_reference downstream still recognizes it.
            # Every non-sentinel source is delegated to the untouched original
            # per-source logic, unchanged.
            import soundfile as sf

            sources = [source for source in sources if source is not None]
            durations = []
            for source in sources:
                if isinstance(source, _RefModAudioSentinel):
                    durations.append(source.latent.shape[-1] / AUDIO_LATENTS_PER_SECOND)
                elif torch.is_tensor(source):
                    durations.append(source.shape[-1] / storage.AUDIO_SAMPLE_RATE)
                else:
                    durations.append(sf.info(source).duration)
            max_duration = 15 / len(sources) if sources and sum(durations) > 15 else None

            waveforms = []
            for source, own_duration in zip(sources, durations):
                if isinstance(source, _RefModAudioSentinel):
                    latent = source.latent
                    if max_duration is not None and own_duration > max_duration:
                        keep_t = max(1, round(max_duration * AUDIO_LATENTS_PER_SECOND))
                        latent = latent[..., :keep_t]
                    rewrapped = _RefModAudioSentinel(latent)
                    rewrapped.hide_ref = getattr(source, "hide_ref", False)  # keep the cap-check decision
                    rewrapped.enc = getattr(source, "enc", None)             # keep the <Audio N> prompt entry
                    waveforms.append(rewrapped)
                    continue
                if torch.is_tensor(source):
                    waveform = source
                else:
                    info = sf.info(source)
                    frames = -1 if max_duration is None else round(max_duration * info.samplerate)
                    audio, sample_rate = sf.read(source, frames=frames, dtype="float32", always_2d=True)
                    waveform = self._waveform(audio, sample_rate)
                if max_duration is not None:
                    waveform = waveform[..., :round(max_duration * storage.AUDIO_SAMPLE_RATE)]
                waveforms.append(waveform)
            return waveforms
        Pipeline._prepare_audio_references = patched_prepare_audio_references
    # else: older Wan2GP builds don't have this function at all -- generate()
    # calls _load_audio_reference/_add_audio_reference directly instead
    # (both already patched above), so nothing extra is needed there.

    if _orig_as_video is not None:
        @functools.wraps(_orig_as_video)
        def patched_as_video(source):
            # generate() runs every entry of `video_sources` (= [input_frames,
            # input_frames2]) through _as_video() itself, *before* looping over
            # them to call _add_video_reference -- so our sentinel has to survive
            # this call too, not just the one inside _add_video_reference, or it
            # crashes here first with "'_RefModVideoSentinel' object has no
            # attribute 'ndim'" before our other patch ever gets a chance to run.
            if isinstance(source, _RefModVideoSentinel):
                return source
            return _orig_as_video(source)
        h3_pipeline._as_video = patched_as_video
    else:
        _log("could not find _as_video in models.minimax_h3.pipeline to patch; "
             "video-kind RefMods will likely fail with an AttributeError at generation time. "
             "Image-kind RefMods and extraction are unaffected.")

    _orig_resize_video = getattr(h3_pipeline, "_resize_video", None)
    if _orig_resize_video is not None:
        @functools.wraps(_orig_resize_video)
        def patched_resize_video(video, height, width):
            # Newer Wan2GP builds resize each reference video to the output
            # resolution right before handing it to _add_video_reference. A
            # RefMod sentinel carries an already-VAE-encoded latent, not pixels
            # -- there is nothing meaningful to bicubic-resize (and no pixel
            # tensor to .permute()), so it passes through untouched and the
            # latent goes into the packed sequence at its own saved
            # resolution, exactly as it did before this step existed.
            if isinstance(video, _RefModVideoSentinel):
                active = _active_pipeline()
                if active is None or not _should_fit(active, width, height):
                    return video
                fitted = _fit_mod_to_phase_1(active, video.latent, width, height, 100.0,
                                             "video", "video RefMod")
                if fitted is video.latent:
                    return video
                shrunk = _RefModVideoSentinel(fitted)
                shrunk.hide_ref = video.hide_ref
                shrunk.enc = video.enc
                return shrunk
            return _orig_resize_video(video, height, width)
        h3_pipeline._resize_video = patched_resize_video
    else:
        _log("no _resize_video found in models.minimax_h3.pipeline -- fine on older Wan2GP "
             "builds that don't have it; on newer ones video-kind RefMods would fail with "
             "\"'_RefModVideoSentinel' object has no attribute 'permute'\".")

    @functools.wraps(_orig_generate)
    def patched_generate(self, *args, **kwargs):
        custom_settings = kwargs.get("custom_settings")
        custom_settings = custom_settings if isinstance(custom_settings, dict) else {}

        extract_job = custom_settings.get(SETTING_EXTRACT)  # legacy two-slot form
        state_json = custom_settings.get(SETTING_GENERATE)
        if not extract_job and state_json:
            # Current form: the extraction spec rides inside the generate slot.
            try:
                parsed = json.loads(state_json) if isinstance(state_json, str) else state_json
                if isinstance(parsed, dict) and EXTRACT_WRAPPER_KEY in parsed:
                    extract_job = parsed[EXTRACT_WRAPPER_KEY]
                    state_json = None
            except Exception:
                pass
        if extract_job:
            set_progress_status = kwargs.get("set_progress_status")
            try:
                _run_extract_job(self, extract_job, set_progress_status=set_progress_status)
            except Exception:
                _log("extraction job failed:\n" + traceback.format_exc())
                if set_progress_status is not None:
                    try:
                        set_progress_status("RefMod extraction failed -- see the console/log for details")
                    except Exception:
                        pass
            return None  # graceful no-output outcome, same as a user-initiated abort

        # Fresh bookkeeping for this call -- every generate() (and every
        # sliding window, each of which is its own call) starts at phase 1.
        state = _reset_gen_state(self)
        previous_active = _set_active_pipeline(self)
        # The full output canvas for this call. Phase 1 of a two-phase run is
        # handed a *smaller* canvas (H3_TWO_PHASE_SCALE); comparing against
        # this is how _should_fit tells the phases apart, so single-phase and
        # phase-2 runs are left exactly as they were.
        try:
            state["full_canvas"] = (int(kwargs.get("width")), int(kwargs.get("height")))
        except (TypeError, ValueError):
            state["full_canvas"] = None
        # How mods are fitted to phase 1's canvas, from the panel's selection.
        state["shrink_method"] = _state_option(state_json, "shrink_method", SHRINK_DEFAULT,
                                               (SHRINK_REENCODE, SHRINK_FAST))
        state["phase1_mods"] = _state_option(state_json, "phase1_mods", PHASE1_DEFAULT,
                                             (PHASE1_FIT, PHASE1_FULL))

        # Which of the two routes this model takes. FL2VA (and the FL2VA
        # ControlNet model) has no reference inputs at all, so its mods are
        # staged for the hooks rather than placed in kwargs.
        _clear_fl2va()
        fl2va = _is_fl2va_pipeline(self)

        # state_json was already read (and cleared if it turned out to carry an
        # extraction job) at the top of this function -- don't re-read it here.
        if state_json:
            if fl2va:
                try:
                    _stage_fl2va_refmods(self, kwargs, state_json)
                except Exception:
                    _clear_fl2va()
                    _log("could not stage RefMods for FL2VA, continuing without them:\n"
                         + traceback.format_exc())
            else:
                try:
                    kwargs = _inject_refmods(self, kwargs, state_json)
                except Exception:
                    _log("could not inject RefMods, continuing without them:\n" + traceback.format_exc())

        try:
            return _orig_generate(self, *args, **kwargs)
        finally:
            # Nothing of this generation may outlive it. Anything still held
            # here keeps the whole pipeline -- and with it ~20 GiB of pinned
            # transformer RAM -- alive after WanGP releases the model, which
            # then cannot load the next one.
            _clear_fl2va()                      # staged mod latents
            _ACTIVE["pipeline"] = previous_active   # restore, for a nested generate()
            _clear_gen_state(self)              # overflow latents from this call
            _INFLUENCE["spans"] = ()            # this generation's reference row spans

    _install_fl2va_hooks(Pipeline)   # _encode_prompt, _prepare_control_rows, transformer forward
    _install_influence_hook()        # _keyframe_timesteps -> build_row_timesteps

    Pipeline._add_image_reference = patched_add_image_reference
    Pipeline._add_video_reference = patched_add_video_reference
    Pipeline.generate = patched_generate
    setattr(Pipeline, _PATCH_MARKER, True)
    _log("patches installed on MiniMaxH3Pipeline (RefMod extraction + injection enabled)")
    return None


# ═══════════════════════════════════════════════════════════════════════════
# Inline Media Generator panel support
# ═══════════════════════════════════════════════════════════════════════════

_PREPARE_INPUTS_PATCH_MARKER = "_h3refmod_prepare_inputs_patched"


def install_prepare_inputs_dict_patch(orig_prepare_inputs_dict, get_state_model_type_fn, set_global_fn,
                                      get_base_model_type_fn=None) -> Optional[str]:
    """Lets the inline RefMods panel (injected onto Wan2GP's own Media
    Generator page, see plugin.py's ``_build_inline_refmods_section``) affect
    generations started from *that page's own* Generate button, without
    duplicating a single one of its fields.

    The inline panel writes the user's RefMod selection into
    ``state[STASH_KEY]`` -- a namespaced key on the session state dict this
    plugin owns, untouched by anything else in Wan2GP. It's stored there
    (rather than directly into the model's settings dict) because *that*
    dict gets rebuilt from the live form fields on every edit (Wan2GP
    autosaves the form continuously via ``save_inputs``/``prepare_inputs_dict
    (target="state")``), which would silently wipe a one-off injection the
    next time the user touched an unrelated field like the prompt.

    This wraps ``prepare_inputs_dict`` (a plain function in wgp.py, patched
    here via ``set_global`` -- Wan2GP's own supported way for a plugin to
    replace one of its globals) so that, on every call, it re-reads
    ``state[STASH_KEY]`` and folds it into that call's ``custom_settings``
    -- surviving exactly the autosave cycle that would otherwise erase it.
    The original function's behavior is fully preserved for every other
    model, and for MiniMax H3 whenever the panel's selection is empty.
    ``get_base_model_type_fn`` (see ``is_minimax_h3_ref2va``) makes this
    correctly recognize a MiniMax H3 finetune even when its own model_type
    name doesn't start with its base architecture's name.
    """
    if getattr(install_prepare_inputs_dict_patch, _PREPARE_INPUTS_PATCH_MARKER, False):
        return None

    def patched_prepare_inputs_dict(target, inputs, model_type=None, model_filename=None):
        state = inputs.get("state") if isinstance(inputs, dict) else None
        result = orig_prepare_inputs_dict(target, inputs, model_type, model_filename)
        try:
            if isinstance(state, dict) and isinstance(result, dict):
                resolved_type = model_type or get_state_model_type_fn(state)
                if is_minimax_h3_refmod_capable(resolved_type, get_base_model_type_fn):
                    stash = state.get(STASH_KEY)
                    existing = dict(result.get("custom_settings") or {})
                    if stash:
                        existing[SETTING_GENERATE] = stash
                        result["custom_settings"] = existing
                    elif SETTING_GENERATE in existing:
                        existing.pop(SETTING_GENERATE, None)
                        result["custom_settings"] = existing or None
        except Exception:
            _log("prepare_inputs_dict patch: RefMod injection failed, leaving settings "
                 "untouched for this call:\n" + traceback.format_exc())
        return result

    try:
        set_global_fn("prepare_inputs_dict", patched_prepare_inputs_dict)
    except Exception as e:
        msg = f"could not patch prepare_inputs_dict ({e!r}); the inline Media Generator panel will not work."
        _log(msg)
        return msg
    setattr(install_prepare_inputs_dict_patch, _PREPARE_INPUTS_PATCH_MARKER, True)
    _log("hooked prepare_inputs_dict so the inline RefMods panel on the Media Generator page "
         "persists across form edits")
    return None


_GET_MODEL_SETTINGS_PATCH_MARKER = "_h3refmod_get_model_settings_patched"


def install_get_model_settings_patch(orig_get_model_settings, set_global_fn,
                                     get_base_model_type_fn=None) -> Optional[str]:
    """Closes a gap the ``prepare_inputs_dict`` patch above doesn't cover:
    `Generate` (``process_prompt_and_add_tasks`` in wgp.py) does *not* call
    ``prepare_inputs_dict`` again -- it reads the task straight out of
    ``get_model_settings(state, model_type)``, a plain cache lookup
    (``state["all_settings"][model_type]``) last refreshed whenever
    ``save_inputs``/``prepare_inputs_dict`` most recently ran. Since that
    only happens on a *native* form field changing (see the docstring
    above), if the very last thing the user touched before clicking
    Generate was a RefMod picker in the inline panel -- not any native
    field -- that cache is stale and the task would be built from
    whatever RefMod selection existed the last time a native field changed,
    not the current one.

    This wraps ``get_model_settings`` itself (also via ``set_global``) so
    the exact same freshest-``state[STASH_KEY]`` injection happens one more
    time, right at the point the task is actually assembled -- the last
    possible moment before it's queued. Every other model, and MiniMax H3
    with an empty selection, are returned completely unchanged.
    ``get_base_model_type_fn`` (see ``is_minimax_h3_ref2va``) makes this
    correctly recognize a MiniMax H3 finetune even when its own model_type
    name doesn't start with its base architecture's name.
    """
    if getattr(install_get_model_settings_patch, _GET_MODEL_SETTINGS_PATCH_MARKER, False):
        return None

    def patched_get_model_settings(state, model_type):
        settings = orig_get_model_settings(state, model_type)
        try:
            if (isinstance(settings, dict) and isinstance(state, dict)
                    and is_minimax_h3_refmod_capable(model_type, get_base_model_type_fn)):
                stash = state.get(STASH_KEY)
                existing = dict(settings.get("custom_settings") or {})
                if stash:
                    existing[SETTING_GENERATE] = stash
                    settings = dict(settings)
                    settings["custom_settings"] = existing
                elif SETTING_GENERATE in existing:
                    existing.pop(SETTING_GENERATE, None)
                    settings = dict(settings)
                    settings["custom_settings"] = existing or None
        except Exception:
            _log("get_model_settings patch: RefMod freshness check failed, leaving settings "
                 "untouched for this call:\n" + traceback.format_exc())
        return settings

    try:
        set_global_fn("get_model_settings", patched_get_model_settings)
    except Exception as e:
        msg = f"could not patch get_model_settings ({e!r}); a RefMod change right before " \
             f"clicking Generate (with no other field touched in between) may not always " \
             f"be picked up."
        _log(msg)
        return msg
    setattr(install_get_model_settings_patch, _GET_MODEL_SETTINGS_PATCH_MARKER, True)
    _log("hooked get_model_settings so the inline panel's RefMod selection is always fresh "
         "at the moment Generate actually queues the task")
    return None


# ═══════════════════════════════════════════════════════════════════════════
# Generation-time injection
# ═══════════════════════════════════════════════════════════════════════════

def _is_image_model(pipeline_self) -> bool:
    """True for P-H3-Image (and H3-Image): a single still, no video and no audio.
    WanGP forces image_mode to 1 for any model whose definition says
    image_outputs, but the pipeline's own flag is the thing that is always
    right, so both count. Since WanGP v19.29 the flag is None, "p_h3_image" or
    "h3_image" instead of a bool: truthiness still holds."""
    return bool(getattr(pipeline_self, "image_model", False))


def _has_audio_vae(pipeline_self) -> bool:
    """P-H3-Image is built with audio_vae=None (minimax_h3_main.model_factory),
    so _encode_audio would raise AttributeError on it. Ask the pipeline rather
    than the model name, which a finetune can change."""
    return getattr(pipeline_self, "audio_vae", None) is not None


def _build_refmod_sentinels(pipeline_self, state_json, window_no, image_output):
    """Parse a saved selection and turn it into sentinels, ready to be placed.

    Shared by the two routes a mod can take into a generation: the Ref2VA one
    (_inject_refmods, which hands them to generate()'s own reference inputs)
    and the FL2VA one (_stage_fl2va_refmods, which cannot use those inputs at
    all -- see the "FL2VA support" section). Returns
    ``(image, video, audio, total_tokens, retention, window_mode)`` or None
    when there is nothing to inject.
    """
    later_window = isinstance(window_no, int) and window_no > 1
    try:
        state = json.loads(state_json)
    except Exception as e:
        _log(f"could not parse RefMod state ({e!r}); ignoring")
        return None
    if EXTRACT_WRAPPER_KEY in state:
        return None  # an extraction spec, not a mod selection (already handled upstream)
    rows = state.get("rows") or []
    if not rows:
        return None
    retention = float(state.get("retention", 1.0))
    curve = state.get("curve")  # [direction, shape, value] or None
    if isinstance(curve, list):
        curve = tuple(curve)
    seed = int(state.get("scramble_seed", -1))
    window_mode = str(state.get("window_mode") or WINDOW_MODE_DEFAULT)
    if window_mode not in (WINDOW_MODE_STILL, WINDOW_MODE_FULL, WINDOW_MODE_FIRST):
        window_mode = WINDOW_MODE_DEFAULT

    loaded_rows = []  # (mod, strength, copies, influence), one per selected row, in order
    for row in rows:
        name = row.get("mod")
        strength = float(row.get("strength", 1.0))
        copies = max(1, min(10, int(row.get("copies", 1))))
        influence = _row_influence(row)
        if not name or strength <= 0.0:
            continue
        try:
            mod = storage.load_refmod(name)
        except Exception as e:
            _log(f"could not load mod {name!r}, skipping ({e!r})")
            continue
        loaded_rows.append((mod, strength, copies, influence))

    if not loaded_rows:
        return None

    if seed >= 0 and len(loaded_rows) > 1:
        rng = random.Random(seed)
        rng.shuffle(loaded_rows)
        keep = rng.randint(max(1, len(loaded_rows) // 2), len(loaded_rows))
        loaded_rows = loaded_rows[:keep]
        _log(f"scramble seed={seed}: kept {len(loaded_rows)}/{len(rows)} row(s), order shuffled")

    image_sentinels, video_sentinels, audio_sentinels = [], [], []
    total_tokens = 0
    for mod, strength, copies, influence in loaded_rows:
        eff = max(0.0, min(2.0, strength * retention))
        latent = mod.weighted_latent(eff, curve=curve)
        if latent is None:
            continue
        total_tokens += mod.token_count
        if mod.kind == "image":
            # An "image" mod can still have more than one latent frame if
            # several still images were stacked together at extraction time
            # (see core.H3RefMod's docstring) -- each frame is an
            # independent image reference, so split it back into one
            # sentinel per frame here rather than sending Wan2GP's
            # single-frame-only image-reference path a multi-frame latent.
            # "Copies" duplicates the whole row's worth of image sentinels.
            t = latent.shape[2]
            for _ in range(copies):
                for j in range(t):
                    sentinel = _RefModImageSentinel(latent[:, :, j:j + 1])
                    # One prompt entry per image, so a two-image mod really
                    # does become <Picture N> and <Picture N+1>.
                    sentinel.enc = _enc_item(mod, "image", j, eff)
                    sentinel.influence = influence
                    image_sentinels.append(sentinel)
        elif mod.kind == "video":
            # Video-kind mods go through Wan2GP's own native reference-video
            # slots directly -- the exact same mechanism "Use Two Reference
            # Videos" uses, one mod per slot -- rather than being merged
            # into a single combined tensor. "Copies" here repeats this
            # mod's own frames within its one slot (extending its own
            # duration) instead of spawning extra slot-consuming instances,
            # since MiniMax H3 only exposes 2 such slots in total.
            if later_window and window_mode == WINDOW_MODE_FIRST:
                continue  # this mod sits out every window after the first
            if later_window and window_mode == WINDOW_MODE_STILL:
                # Keep the identity, drop the motion: one still reference,
                # the mod's own first latent frame. A whole clip handed to a
                # later window can surface a few of its frames at the window
                # boundary; a single still cannot.
                still = _RefModImageSentinel(latent[:, :, :1])
                still.enc = _enc_as_still(_enc_item(mod, "video", 0, eff))
                still.influence = influence
                image_sentinels.append(still)
                continue
            if copies > 1:
                latent = latent.repeat(1, 1, copies, 1, 1)
            sentinel = _RefModVideoSentinel(latent)
            sentinel.enc = _enc_item(mod, "video", 0, eff)
            sentinel.influence = influence
            video_sentinels.append(sentinel)
        else:  # "audio"
            # Same pattern as video-kind mods, one slot per mod (2 native
            # audio-reference slots total); "copies" repeats this mod's own
            # time-axis frames within its one slot rather than spawning a
            # second one.
            if copies > 1:
                latent = latent.repeat(1, 1, 1, copies)
            sentinel = _RefModAudioSentinel(latent)
            # No influence on audio, deliberately: an audio condition row sits
            # in layout.audio_indices and takes AUDIO_COND_TIMESTEP, while the
            # spans build_row_timesteps accepts index layout.video_indices.
            # There is no trained channel to carry it, so the slider is hidden
            # on audio rows and the value is dropped here rather than stored
            # somewhere it could never act.
            # Audio prompt entries carry no pixels at all -- the label is the
            # whole thing -- so an audio mod always gets one.
            sentinel.enc = {"type": "audio"} if PROMPT_LABELS_FOR_REFMODS else None
            audio_sentinels.append(sentinel)

    if not image_sentinels and not video_sentinels and not audio_sentinels:
        return None

    # Image / single-frame output: a reference *video* has no place to go.
    # WanGP handles its own live case by folding only the first reference
    # video into the image references and switching reference videos off
    # entirely ("if image_outputs and video_references: input_ref_images =
    # [..., guide_to_float(input_frames)]; video_references = False" in
    # pipeline.generate). If we put video RefMods in the native video slots
    # here, that same code would keep the first one and silently drop any
    # others. Convert them ourselves instead -- one still reference per mod,
    # from its first latent frame, exactly what the image path can use.
    if audio_sentinels and not _has_audio_vae(pipeline_self):
        _log(f"this model has no audio VAE (P-H3-Image generates a still image, nothing else), so "
             f"{len(audio_sentinels)} audio-kind RefMod(s) are skipped -- they would crash the "
             f"generation. Image and video mods are unaffected.")
        audio_sentinels = []
        if not image_sentinels and not video_sentinels:
            return None

    if image_output and video_sentinels:
        for sentinel in video_sentinels:
            still = _RefModImageSentinel(sentinel.latent[:, :, :1])
            still.enc = _enc_as_still(sentinel.enc)
            still.influence = sentinel.influence
            image_sentinels.append(still)
        _log(f"image output mode: {len(video_sentinels)} video-kind RefMod(s) converted to "
             f"still image references (first frame each) -- a reference video has no meaning "
             f"for a single-frame output, and WanGP would otherwise keep only the first one.")
        video_sentinels = []

    return (image_sentinels, video_sentinels, audio_sentinels, total_tokens, retention, window_mode)


def _inject_refmods(pipeline_self, kwargs: dict, state_json: str) -> dict:
    """The Ref2VA route: place the mods in generate()'s own reference inputs."""
    window_no = kwargs.get("window_no")
    built = _build_refmod_sentinels(
        pipeline_self, state_json, window_no,
        image_output=((int(kwargs.get("image_mode") or 0) > 0 or _is_image_model(pipeline_self))
                      and not getattr(pipeline_self, "audio_only", False)))
    if built is None:
        return kwargs
    image_sentinels, video_sentinels, audio_sentinels, total_tokens, retention, window_mode = built
    later_window = isinstance(window_no, int) and window_no > 1

    state = _gen_state(pipeline_self)

    # Live (non-RefMod) references already in this generation -- they still
    # count against Wan2GP's inline 12/9/2/2 check, so RefMods get whatever
    # room is left before we start hiding them from it.
    video_prompt_type = str(kwargs.get("video_prompt_type") or "")
    audio_prompt_type = str(kwargs.get("audio_prompt_type") or "")
    live_img = len(kwargs.get("input_ref_images") or [])
    live_vid = ((kwargs.get("input_frames") is not None and "V" in video_prompt_type)
                + (kwargs.get("input_frames2") is not None and "+" in video_prompt_type)
                + (kwargs.get("input_frames3") is not None and "*" in video_prompt_type))
    live_aud = ((kwargs.get("audio_guide") is not None and "A" in audio_prompt_type)
                + (kwargs.get("audio_guide2") is not None and "B" in audio_prompt_type)
                + (kwargs.get("audio_guide3") is not None and "D" in audio_prompt_type))

    if image_sentinels:
        existing = kwargs.get("input_ref_images") or []
        kwargs["input_ref_images"] = list(existing) + image_sentinels

    native_videos = []
    if video_sentinels:
        remaining = list(video_sentinels)
        if remaining and kwargs.get("input_frames") is None:
            kwargs["input_frames"] = remaining.pop(0)
            native_videos.append(kwargs["input_frames"])
            if "V" not in video_prompt_type:
                video_prompt_type += "V"
        if remaining and kwargs.get("input_frames2") is None:
            kwargs["input_frames2"] = remaining.pop(0)
            native_videos.append(kwargs["input_frames2"])
            if "V" not in video_prompt_type:
                video_prompt_type += "V"
            if "+" not in video_prompt_type:
                video_prompt_type += "+"
        # Newer Wan2GP builds expose a third native reference-video slot
        # (input_frames3, enabled by "*"). Use it when it exists, so a third
        # video RefMod travels the native path -- including through the
        # phase-2 refinement pass, which re-reads video_sources -- instead of
        # being appended directly.
        if remaining and "input_frames3" in _generate_params and kwargs.get("input_frames3") is None:
            kwargs["input_frames3"] = remaining.pop(0)
            native_videos.append(kwargs["input_frames3"])
            if "V" not in video_prompt_type:
                video_prompt_type += "V"
            if "*" not in video_prompt_type:
                video_prompt_type += "*"
        # Wan2GP's generate() only reads two video kwargs; the rest are added
        # straight into refs/visual_latents after the cap check instead.
        for sentinel in remaining:
            latent = sentinel.latent
            state["overflow_visual"].append((latent, {
                "kind": "video", "latent_t": latent.shape[2],
                "latent_h": latent.shape[-2], "latent_w": latent.shape[-1], "ref_audio_t": 0}))
        if remaining:
            _log(f"{len(remaining)} video-kind RefMod(s) beyond Wan2GP's two native "
                 f"reference-video slots will be added directly")
        kwargs["video_prompt_type"] = video_prompt_type

    native_audios = []
    if audio_sentinels:
        if "K" in audio_prompt_type:
            # "Use reference-video soundtrack(s)" (K) reads audio_guide/audio_guide2
            # as the soundtrack for the reference video(s) -- the exact slots
            # audio-kind RefMods need. Skip rather than silently overwrite it.
            _log(f"skipped {len(audio_sentinels)} audio-kind RefMod(s) -- 'Use reference-video "
                 f"soundtrack(s)' is already using the audio reference slots for this generation. "
                 f"Turn that off to use audio-kind RefMods instead.")
        else:
            remaining_audio = list(audio_sentinels)
            if remaining_audio and kwargs.get("audio_guide") is None:
                kwargs["audio_guide"] = remaining_audio.pop(0)
                native_audios.append(kwargs["audio_guide"])
                if "A" not in audio_prompt_type:
                    audio_prompt_type += "A"
            if remaining_audio and kwargs.get("audio_guide2") is None:
                kwargs["audio_guide2"] = remaining_audio.pop(0)
                native_audios.append(kwargs["audio_guide2"])
                if "B" not in audio_prompt_type:
                    audio_prompt_type += "B"
            # Third native audio slot on newer builds (audio_guide3, flag "D").
            if remaining_audio and "audio_guide3" in _generate_params and kwargs.get("audio_guide3") is None:
                kwargs["audio_guide3"] = remaining_audio.pop(0)
                native_audios.append(kwargs["audio_guide3"])
                if "D" not in audio_prompt_type:
                    audio_prompt_type += "D"
            for sentinel in remaining_audio:
                latent = sentinel.latent
                state["overflow_audio"].append((latent, {"kind": "audio", "ref_audio_t": latent.shape[-1]}))
            if remaining_audio:
                _log(f"{len(remaining_audio)} audio-kind RefMod(s) beyond Wan2GP's two native "
                     f"audio-reference slots will be added directly")
            kwargs["audio_prompt_type"] = audio_prompt_type

    # Decide which RefMods stay visible to Wan2GP's inline cap check and
    # which get hidden from it (and restored in place right after). Visible
    # as many as fit -- that keeps the separate "at least as many visual as
    # audio references" check satisfied whenever a live audio clip relies on
    # RefMod visuals -- in the same order generate() will process them.
    room_total = _NATIVE_CAP_TOTAL - (live_img + live_vid + live_aud)
    room = {"image": _NATIVE_CAP_IMAGE - live_img, "video": _NATIVE_CAP_VIDEO - live_vid,
            "audio": _NATIVE_CAP_AUDIO - live_aud}
    visible_visual = live_img + live_vid
    visible_audio = live_aud
    for kind, sentinels in (("image", image_sentinels), ("video", native_videos), ("audio", native_audios)):
        for sentinel in sentinels:
            fits = room_total > 0 and room[kind] > 0
            if kind == "audio":
                fits = fits and visible_audio + 1 <= visible_visual
            sentinel.hide_ref = not fits
            if fits:
                room_total -= 1
                room[kind] -= 1
                if kind == "audio":
                    visible_audio += 1
                else:
                    visible_visual += 1

    where = f" [sliding window {window_no}, video mods: {window_mode}]" if later_window else ""
    _log(f"injecting {len(image_sentinels)} image-kind + {len(video_sentinels)} video-kind + "
         f"{len(audio_sentinels)} audio-kind RefMod reference(s), "
         f"retention={retention:.2f} (~{total_tokens} tokens){where}")
    return kwargs


# ═══════════════════════════════════════════════════════════════════════════
# FL2VA support
# ═══════════════════════════════════════════════════════════════════════════
#
# The Ref2VA route cannot work on FL2VA: the pipeline is built with
# reference_mode=False, which skips every reference-building step, and any
# value left in input_ref_images / input_frames raises
#   "Image, video, and audio references require the Ref2VA checkpoint"
# (pipeline.py, in generate()).
#
# The transformer itself, though, is model-agnostic. MiniMaxH3Model._layout
# picks build_ref2va_packed_sequence purely on payload["refs"] being
# non-empty, and that packer already accepts first/last-frame keyframe
# anchors alongside references -- so FL2VA's own start/end frames survive.
# The ComfyUI original relies on exactly this: its Apply node appends ref
# blocks to whatever conditioning it is given, FL2VA included.
#
# So on FL2VA the mods bypass generate()'s reference inputs entirely:
#   * their latents are appended to the condition latents inside
#     _prepare_condition_rows (phase 1, plain phase 2, and tiled phase 2,
#     which appends reference rows whole to every tile), and
#   * payload["refs"] is filled in at the top of the transformer's forward
#     whenever generate() left it empty -- phase 1 builds it as None and both
#     phase-2 paths reset it to None.
#
# The ControlNet model's control rows carry one blank row per condition row
# ahead of the video, and that block is built from condition_latents BEFORE
# the mods are appended, so _prepare_control_rows is patched to count them
# too -- otherwise _control_stream raises "control rows must match the packed
# video rows".

_FL2VA = {"active": False, "visual": [], "audio": [], "entries": [], "announced": False,
          "presentation": [], "visual2": [], "entries2": [], "calls": 0, "pass_no": 1,
          "labels_logged": False}


def _clear_fl2va() -> None:
    _FL2VA.update(active=False, visual=[], audio=[], entries=[], announced=False, presentation=[],
                  visual2=[], entries2=[], calls=0, pass_no=1, labels_logged=False)


def _transformer_has_control(transformer) -> bool:
    """Control checkpoints attach a ControlBlock to their DiT blocks; FL2VA
    (and FL2VA finetunes such as VDN) do not."""
    try:
        return any(getattr(block, "control", None) is not None
                   for block in getattr(transformer, "blocks", None) or ())
    except Exception:
        return False


def _is_fl2va_pipeline(pipeline_self) -> bool:
    """A loaded pipeline that takes the FL2VA route: not reference_mode (so
    Ref2VA is excluded), not Viggle's fixed-prompt mode, not audio-only."""
    return (FL2VA_REFMODS
            and not getattr(pipeline_self, "reference_mode", False)
            and getattr(pipeline_self, "fixed_prompt", None) is None
            and not getattr(pipeline_self, "audio_only", False)
            and (CONTROLNET_REFMODS
                 or not _transformer_has_control(getattr(pipeline_self, "transformer", None))))


def _phase_1_canvas(out_w, out_h):
    """What pipeline.generate() reduces the canvas to for phase 1 of a
    two-phase run: round(size / H3_TWO_PHASE_SCALE / 32) * 32, floor 32."""
    return (max(32, round(int(out_w) / 2.0 / 32) * 32),
            max(32, round(int(out_h) / 2.0 / 32) * 32))


def _stage_fl2va_refmods(pipeline_self, kwargs, state_json) -> bool:
    """Load the selection and stage it for the FL2VA hooks. Order matters:
    the packer assigns condition rows to references in list order, so the
    entries are built in exactly the order their latents get appended."""
    built = _build_refmod_sentinels(
        pipeline_self, state_json, kwargs.get("window_no"),
        image_output=((int(kwargs.get("image_mode") or 0) > 0 or _is_image_model(pipeline_self))
                      and not getattr(pipeline_self, "audio_only", False)))
    if built is None:
        return False
    image_sentinels, video_sentinels, audio_sentinels, total_tokens, retention, _mode = built

    # FL2VA cannot size mods inside generate() the way the Ref2VA hooks do
    # (those run per reference, from the canvas that phase was handed), so
    # each pass gets its own copy, sized up front.
    out_w, out_h = kwargs.get("width"), kwargs.get("height")
    two_phase = int(kwargs.get("guide_phases") or 1) > 1 and kwargs.get("frozen_control_video") is None

    def sized(latent, label, pass_no):
        if not (two_phase and pass_no == 1) or not out_w or not out_h:
            return latent
        cw, ch = _phase_1_canvas(out_w, out_h)
        return _fit_mod_to_phase_1(pipeline_self, latent, cw, ch, 100.0, label, f"{label} RefMod")

    def build_pass(pass_no):
        visual, entries = [], []
        for sentinel in image_sentinels:
            latent = sized(sentinel.latent, "image", pass_no)
            visual.append(latent)
            entries.append(_with_influence(sentinel,
                {"kind": "image", "latent_h": latent.shape[-2], "latent_w": latent.shape[-1]}))
        for sentinel in video_sentinels:
            latent = sized(sentinel.latent, "video", pass_no)
            visual.append(latent)
            entries.append(_with_influence(sentinel,
                {"kind": "video", "latent_t": latent.shape[2], "latent_h": latent.shape[-2],
                 "latent_w": latent.shape[-1], "ref_audio_t": 0}))
        # Phase 2 reuses phase 1's audio rows, so every audio entry stays.
        for sentinel in audio_sentinels:
            entries.append({"kind": "audio", "ref_audio_t": sentinel.latent.shape[-1]})
        return visual, entries

    visual, entries = build_pass(1)
    visual2, entries2 = build_pass(2) if two_phase else (visual, entries)

    labels = []
    if PROMPT_LABELS_FOR_REFMODS:
        # In the order the references are packed: pictures, videos, then audio.
        labels = [s.enc for s in image_sentinels + video_sentinels if isinstance(s.enc, dict)]
        labels += [{"type": "audio"} for _ in audio_sentinels]

    _FL2VA.update(active=True, visual=visual, audio=[s.latent for s in audio_sentinels],
                  entries=entries, announced=False, presentation=labels, visual2=visual2,
                  entries2=entries2, calls=0, pass_no=1, labels_logged=False)
    _log(f"FL2VA: staging {len(image_sentinels)} image-kind + {len(video_sentinels)} video-kind + "
         f"{len(audio_sentinels)} audio-kind RefMod reference(s), retention={retention:.2f} "
         f"(~{total_tokens} tokens)")
    return True


def _append_fl2va_rows(pipeline_self, visual_latents, audio_latents) -> None:
    """From _prepare_condition_rows: add the staged mods to this pass's
    condition latents. Audio only on the first pass -- both phase-2 paths
    pass a throwaway [] for audio and keep phase 1's audio rows."""
    if (not _FL2VA["active"] or getattr(pipeline_self, "reference_mode", False)
            or not isinstance(visual_latents, list)):
        return
    first_pass = _FL2VA["calls"] == 0
    _FL2VA["calls"] += 1
    _FL2VA["pass_no"] = 1 if first_pass else 2
    visual_latents.extend(_FL2VA["visual"] if first_pass else _FL2VA["visual2"])
    if first_pass and isinstance(audio_latents, list):
        audio_latents.extend(_FL2VA["audio"])


def _fl2va_report(model, payload, video_x, audio_x) -> None:
    """One-shot row accounting, printed the first time a pass reaches the
    transformer. Everything here is derived the same way the real packer and
    the real row assembly do it, so a disagreement on any line is a concrete
    bug rather than a guess. Purely diagnostic -- it changes nothing."""
    try:
        patch = tuple(getattr(model, "patch_size", (1, 2, 2)))
        text_len = int(payload["text_token_tags"].view(-1).numel())
        refs = payload.get("refs") or ()
        keyframes = payload.get("keyframes") or ()
        _, _, latent_t, latent_h, latent_w = video_x.shape
        rows_per_target = (latent_h // patch[1]) * (latent_w // patch[2])

        keyframe_rows = sum(int(k.get("latent_frame_count", 1)) for k in keyframes) * rows_per_target
        ref_video_rows = sum(int(r.get("latent_t", 1)) * (int(r.get("latent_h", 0)) // patch[1])
                             * (int(r.get("latent_w", 0)) // patch[2])
                             for r in refs if r.get("kind") != "audio")
        ref_audio_rows = sum(int(r.get("ref_audio_t", 0)) * 2 for r in refs)
        keyframe_audio_rows = sum(int(k.get("latent_frame_count", 1))
                                  for k in (payload.get("audio_keyframes") or ())) * 2

        cond_video = payload.get("cond_video_rows")
        cond_audio = payload.get("cond_audio_rows")
        fed_video = 0 if cond_video is None else int(cond_video.shape[0])
        fed_audio = 0 if cond_audio is None else int(cond_audio.shape[0])
        want_video = keyframe_rows + ref_video_rows
        want_audio = keyframe_audio_rows + ref_audio_rows

        target_video = latent_t * rows_per_target
        target_audio = int(audio_x.shape[-1]) * 2

        _log(f"FL2VA check | text {text_len} | keyframes {len(keyframes)} ({keyframe_rows} rows) "
             f"| refs {len(refs)} ({ref_video_rows} video + {ref_audio_rows} audio rows) "
             f"| target {target_video} video + {target_audio} audio")
        ok_v = fed_video == want_video
        ok_a = fed_audio == want_audio
        _log(f"FL2VA check | condition video rows fed {fed_video} vs packer expects {want_video} "
             f"-> {'OK' if ok_v else 'MISMATCH'}")
        _log(f"FL2VA check | condition audio rows fed {fed_audio} vs packer expects {want_audio} "
             f"-> {'OK' if ok_a else 'MISMATCH'}")
        if not (ok_v and ok_a):
            _log("FL2VA check | the condition rows and the packed layout disagree -- this WILL "
                 "produce a broken render. Please report these lines.")
        ctrl = payload.get("control_rows")
        if ctrl is not None:
            _log(f"FL2VA check | control rows {int(ctrl.shape[0])} vs video rows "
                 f"{want_video + target_video} -> "
                 f"{'OK' if int(ctrl.shape[0]) == want_video + target_video else 'MISMATCH'}")
    except Exception:
        _log("FL2VA check: could not compute the row report (diagnostic only):\n"
             + traceback.format_exc())


_FL2VA_HOOKS_MARKER = "_h3refmod_fl2va_hooks"


def _install_fl2va_hooks(Pipeline) -> None:
    if not FL2VA_REFMODS or getattr(Pipeline, _FL2VA_HOOKS_MARKER, False):
        return
    setattr(Pipeline, _FL2VA_HOOKS_MARKER, True)

    _orig_encode_prompt = getattr(Pipeline, "_encode_prompt", None)
    if _orig_encode_prompt is not None:
        @functools.wraps(_orig_encode_prompt)
        def patched_encode_prompt(self, prompt, presentation, *args, **kwargs):
            # FL2VA builds its presentation from its own keyframes; the staged
            # labels go *after* them, so a start frame stays <Picture 1>.
            if _FL2VA["active"] and _FL2VA.get("presentation") and isinstance(presentation, list):
                presentation.extend(_FL2VA["presentation"])
                if not _FL2VA.get("labels_logged"):
                    _FL2VA["labels_logged"] = True
                    counts = {"image": 0, "video": 0, "audio": 0}
                    names = {"image": "Picture", "video": "Video", "audio": "Audio"}
                    named = []
                    for item in presentation:
                        kind = item.get("type")
                        if kind in counts:
                            counts[kind] += 1
                            if any(item is ours for ours in _FL2VA["presentation"]):
                                named.append(f"<{names[kind]} {counts[kind]}>")
                    _log("FL2VA: RefMods in the prompt as " + (", ".join(named) or "none"))
            return _orig_encode_prompt(self, prompt, presentation, *args, **kwargs)
        Pipeline._encode_prompt = patched_encode_prompt

    _orig_prepare_control_rows = getattr(Pipeline, "_prepare_control_rows", None)
    if _orig_prepare_control_rows is not None and CONTROLNET_REFMODS:
        @functools.wraps(_orig_prepare_control_rows)
        def patched_prepare_control_rows(self, control_frames, masks, frame_anchors, frame_count,
                                         height, width, condition_latents, *args, **kwargs):
            # One blank control row per condition row. The mods are appended to
            # the condition latents later (in _prepare_condition_rows), so this
            # block has to account for them here or the two row counts diverge.
            if _FL2VA["active"] and _FL2VA["visual"] and isinstance(condition_latents, (list, tuple)):
                condition_latents = list(condition_latents) + list(_FL2VA["visual"])
                _log(f"FL2VA ControlNet: control rows padded for {len(_FL2VA['visual'])} "
                     f"RefMod reference(s)")
            return _orig_prepare_control_rows(self, control_frames, masks, frame_anchors, frame_count,
                                              height, width, condition_latents, *args, **kwargs)
        Pipeline._prepare_control_rows = patched_prepare_control_rows

    try:
        from models.minimax_h3 import transformer as h3_transformer
        Model = h3_transformer.MiniMaxH3Model
    except Exception as e:
        _log(f"could not reach MiniMaxH3Model ({e!r}); RefMods will not work on FL2VA. "
             f"Ref2VA is unaffected.")
        return
    if getattr(Model, _FL2VA_HOOKS_MARKER, False):
        return
    setattr(Model, _FL2VA_HOOKS_MARKER, True)
    _orig_forward = Model.forward

    @functools.wraps(_orig_forward)
    def patched_forward(self, video_x, audio_x, sigma_video, sigma_audio, context, payload,
                        *args, **kwargs):
        # Only ever fills a payload generate() left empty, so a Ref2VA run --
        # which sets payload["refs"] itself -- is never touched.
        if _FL2VA["active"] and _FL2VA["entries"] and isinstance(payload, dict) and not payload.get("refs"):
            payload["refs"] = list(_FL2VA["entries2"] if _FL2VA["pass_no"] == 2 else _FL2VA["entries"])
            if not _FL2VA["announced"]:
                _FL2VA["announced"] = True
                _log(f"FL2VA: {len(payload['refs'])} RefMod reference(s) attached to the "
                     f"transformer payload (pass {_FL2VA['pass_no']}) -- the reference-aware "
                     f"packer is now in use")
                _fl2va_report(self, payload, video_x, audio_x)

        return _orig_forward(self, video_x, audio_x, sigma_video, sigma_audio, context, payload,
                             *args, **kwargs)

    Model.forward = patched_forward



# ═══════════════════════════════════════════════════════════════════════════
# Influence: how much authority a reference carries
# ═══════════════════════════════════════════════════════════════════════════
#
# Strength (core.weighted_latent) blends a mod toward a blurred copy of
# itself. That changes *what the reference says* -- how much fine detail it
# carries -- but every downstream step still treats the result as a
# full-authority reference. It is a content dial, not an influence dial.
#
# Influence is the other one, and the model has a trained channel for it.
# Every condition row is built as
#
#     rows * timestep + noise * (1 - timestep)          (pipeline._prepare_condition_rows)
#
# with VISUAL_COND_TIMESTEP = MINIMAX_H3_KEYFRAME_NOISE_AUG = 0.999, and that
# same timestep is *declared* to the DiT through build_row_timesteps, which
# accepts arbitrary (start, stop, timestep) spans over layout.video_indices.
# A lower timestep therefore means "this row is noisy, trust it less", which
# the model already knows how to act on. WanGP uses exactly this for its own
# strength slider on end images and injected frames:
#
#     soft_anchor_timestep = float(input_video_strength) if ... < VISUAL_COND_TIMESTEP
#
# It is simply never wired to *references*. This section wires it, which
# takes two halves that must agree:
#
#   1. the row values   -> _prepare_condition_rows, by extending the
#      `keyframes` list it indexes positionally against visual_latents;
#   2. the declared timestep -> transformer._keyframe_timesteps, whose spans
#      reach build_row_timesteps.
#
# Doing only (1) would noise a row and then tell the model it is clean. That
# is not a weaker reference, it is a corrupted one -- so both are installed
# together, or neither.
#
# Visual references only: audio condition rows take AUDIO_COND_TIMESTEP and
# build_row_timesteps has no per-span mechanism for them.

VISUAL_COND_TIMESTEP_DEFAULT = 0.999   # MINIMAX_H3_KEYFRAME_NOISE_AUG; the real one is read at runtime
REF_INFLUENCE_KEY = "_h3refmod_influence"   # rides in the ref entry; _prepared_references ignores unknown keys

# (start, stop, timestep) spans into layout.video_indices, recorded by
# _condition_influence when it builds the condition rows and read by the
# _keyframe_timesteps hook. One pass's worth: replaced at the next
# _prepare_condition_rows, cleared when a generation ends.
_INFLUENCE = {"spans": ()}


def _visual_cond_timestep():
    try:
        from models.minimax_h3 import transformer as h3_transformer
        return float(h3_transformer.VISUAL_COND_TIMESTEP)
    except Exception:
        return VISUAL_COND_TIMESTEP_DEFAULT


def _as_influence(value):
    """A panel value to a condition timestep, or None to leave the model's
    default alone. Mirrors WanGP's own rule for input_video_strength: only
    values below the default mean anything, and the value *is* the timestep.
    Clamped above 0 because a timestep of 0 is pure noise, i.e. a reference
    that carries nothing while still costing its tokens."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    default = _visual_cond_timestep()
    if not (value < default):
        return None
    return max(0.05, min(value, default))


INFLUENCE_PCT_OFF = 100     # the top of the dial: the model's own default
INFLUENCE_T_FLOOR = 0.30    # below this a condition row is mostly noise
INFLUENCE_T_CEILING = 0.80  # above this a row still holds ~97% of the reference


def _influence_from_percent(value):
    """The Influence dial (0..100) as a condition timestep, or None for off.

    The dial deliberately is *not* the timestep itself. A condition row is
    built as `t * latent + (1 - t) * noise`, so what reaches attention scales
    with t / (1 - t): at t = 0.9 the reference still outweighs the noise 9 to
    1, at t = 0.8 it is 4 to 1, and both of those read as a clean reference
    (cosine similarity to the untouched row is 0.994 and 0.970). Everything
    perceptible happens as that ratio approaches 1, around t = 0.5.

    A dial that *was* the timestep therefore spent 42% of its travel between
    1.0 and 0.6, where almost nothing changes, and another 26% below 0.3,
    where the row is noise and the reference is gone either way. Mapping
    0..99 linearly onto [0.30, 0.80] instead puts the whole travel in the
    band that does something, at 0.005 of timestep per notch.
    """
    try:
        pct = float(value)
    except (TypeError, ValueError):
        return None
    if pct != pct or pct >= INFLUENCE_PCT_OFF:   # NaN, or the top of the dial
        return None
    span = (INFLUENCE_T_CEILING - INFLUENCE_T_FLOOR) / INFLUENCE_PCT_OFF
    return INFLUENCE_T_FLOOR + max(0.0, pct) * span


def _row_influence(row):
    """One picker row's condition timestep. `influence_pct` is the current
    0..100 dial; `influence` is the raw-timestep scale the dial used in
    v0.46.x, still read so a selection saved then keeps behaving as it did."""
    if not isinstance(row, dict):
        return None
    if row.get("influence_pct") is not None:
        return _influence_from_percent(row.get("influence_pct"))
    return _as_influence(row.get("influence"))


def _with_influence(sentinel, entry):
    """Same as _place_refmod_ref does for the Ref2VA route: keep a
    sentinel's influence with its own reference entry."""
    influence = getattr(sentinel, "influence", None)
    return entry if influence is None else dict(entry, **{REF_INFLUENCE_KEY: float(influence)})


def _latent_video_rows(latent, patch_size) -> int:
    """Condition video rows one visual latent occupies, counted the way
    packing.patchify_video_latents counts them: it collapses
    (batch, channels, t, h, w) into batch * t//pt * h//ph * w//pw rows."""
    shape = tuple(int(n) for n in latent.shape)
    if len(shape) != 5:
        raise TypeError(f"expected a (batch, channels, t, h, w) latent, got shape {shape}")
    patch_t, patch_h, patch_w = (int(n) for n in patch_size)
    return shape[0] * (shape[2] // patch_t) * (shape[3] // patch_h) * (shape[4] // patch_w)


def _condition_influence(pipeline_self, visual_latents, keyframes):
    """Both halves of Influence, from a single walk over the visual latents.

    Returns an extended `keyframes` list, which makes _prepare_condition_rows
    build each reference's rows at that reference's own condition timestep (it
    reads the list positionally against visual_latents and only ever asks it
    for "timestep"), and records the matching row spans in _INFLUENCE["spans"],
    which is what the hook hands to build_row_timesteps so the DiT is told the
    very same thing.

    Both numbers come out of the same walk over the same list, counted from
    each latent's own shape, so the rows that were noised and the rows declared
    noisy cannot drift apart. When anything about the line-up cannot be
    confirmed, neither half happens: a reference left at the model's default is
    merely a reference at full authority, whereas a row built noisy and then
    declared clean is a corrupted one."""
    if not visual_latents:
        return keyframes   # an audio-only rebuild: it touches no video row
    refs = _active_refs(pipeline_self)
    if not refs:
        return keyframes
    wanted = []
    for ref in refs:
        if not isinstance(ref, dict) or ref.get("kind") == "audio":
            continue   # an audio reference holds no visual row to carry a timestep
        wanted.append(_as_influence(ref.get(REF_INFLUENCE_KEY)))
    if not any(timestep is not None for timestep in wanted):
        return keyframes
    kept = list(keyframes or ())
    if getattr(pipeline_self, "remake_mode", None):
        # Remake strips the keyframe rows back off cond_video_rows afterwards
        # and drops the keyframes from the payload, which moves every row we
        # would have recorded. Leave the references at the default instead.
        _log("influence: remake mode renumbers the condition rows, so every reference keeps the "
             "model's default condition timestep for this generation. Strength is unaffected.")
        return keyframes
    if len(kept) + len(wanted) != len(visual_latents):
        _log(f"influence: {len(visual_latents)} visual latents but {len(kept)} keyframes + "
             f"{len(wanted)} references -- cannot line them up, so every reference keeps the "
             f"model's default condition timestep for this generation. Strength is unaffected.")
        return keyframes
    patch_size = pipeline_self.transformer.patch_size
    extra, spans = [], []
    offset = sum(_latent_video_rows(latent, patch_size) for latent in visual_latents[:len(kept)])
    for timestep, latent in zip(wanted, visual_latents[len(kept):]):
        rows = _latent_video_rows(latent, patch_size)
        if timestep is None:
            extra.append({})
        else:
            extra.append({"timestep": float(timestep)})
            spans.append((offset, offset + rows, float(timestep)))
        offset += rows
    _INFLUENCE["spans"] = tuple(spans)
    return kept + extra


def _active_refs(pipeline_self):
    """The reference entries of the pass being prepared, by whichever route
    put them there."""
    if _FL2VA["active"]:
        return _FL2VA["entries2"] if _FL2VA["pass_no"] == 2 else _FL2VA["entries"]
    state = _gen_state(pipeline_self)
    return state.get("refs2") if state.get("phase") == 2 and state.get("refs2") else state.get("refs")


_INFLUENCE_MARKER = "_h3refmod_influence_hook"


def _install_influence_hook() -> None:
    """Make transformer._keyframe_timesteps also report the reference spans.

    build_row_timesteps applies these spans right after it fills in the default
    condition timestep, so a reference's own timestep lands on exactly its own
    rows. The spans are recorded by _condition_influence, which is the same
    walk that built those rows, and they hold for every denoising step of the
    pass -- as the native soft keyframes do, whose timestep is fixed too."""
    try:
        from models.minimax_h3 import transformer as h3_transformer
    except Exception as e:
        _log(f"could not reach the transformer module ({e!r}); the Influence slider will have no "
             f"effect. Strength is unaffected.")
        return
    if getattr(h3_transformer._keyframe_timesteps, _INFLUENCE_MARKER, False):
        return
    _orig_keyframe_timesteps = h3_transformer._keyframe_timesteps

    @functools.wraps(_orig_keyframe_timesteps)
    def patched_keyframe_timesteps(keyframes, rows_per_frame):
        spans = list(_orig_keyframe_timesteps(keyframes, rows_per_frame))
        spans.extend(_INFLUENCE["spans"])
        return spans

    setattr(patched_keyframe_timesteps, _INFLUENCE_MARKER, True)
    h3_transformer._keyframe_timesteps = patched_keyframe_timesteps
    _log("influence: hooked _keyframe_timesteps so a RefMod's condition timestep reaches the DiT")



# ═══════════════════════════════════════════════════════════════════════════
# Extraction
# ═══════════════════════════════════════════════════════════════════════════

PROMPT_LABELS_FOR_REFMODS = True   # give each RefMod its own <Picture N> /
                                   # <Video N> / <Audio N> entry in the prompt

# What a video-kind mod does on sliding windows after the first one. Image and
# audio mods always reach every window, which is what WanGP itself does with
# live references: src_ref_images and audio_guide are both assigned once,
# before the window loop in wgp.py, and handed to every generate() call, and a
# reference video ("-") is re-extracted from frame 0 on every window
# (guide_frames_extract_start = 0 if reference_videos). Video mods are the one
# case worth a choice, because a whole clip given to a later window can let a
# few of its own frames surface at the window boundary.
WINDOW_MODE_STILL = "still"   # first latent frame only, as an image reference
WINDOW_MODE_FULL = "full"     # the whole clip, exactly like a live reference video
WINDOW_MODE_FIRST = "first"   # nothing at all after window 1
WINDOW_MODE_DEFAULT = WINDOW_MODE_STILL


_VAE_SPATIAL_FACTOR = 16   # pixels per latent cell, both axes


# ── How a mod is fitted to phase 1's canvas ───────────────────────────────
#
# Two choices, both from the Refmod-Fork, both only ever relevant on a
# two-phase run (phase 2 and single-phase runs get the full canvas and are
# left alone):
#
# "Shrink method". _fit_latent_to_canvas averages VAE latent cells, which is
# not the same operation as shrinking the picture: it blurs fine detail, and
# a face is the first thing to go. Re-encoding instead -- decode the mod,
# resize the *pixels*, encode again with the generation's own VAE -- gives
# the same latent size from a properly resampled picture. It costs one VAE
# round trip per mod and size, cached, and is the default.
#
# "Mods in phase 1", the default. Not shrinking at all. Phase 1 is where a
# two-phase run settles identity (phase 2 restarts from
# H3_PHASE_2_NOISE_LEVEL_START, 0.9035, and only refines), so a mod that
# arrives there soft has little left to give. It does cost several times the
# reference tokens -- 9x for a 90x160 mod at a 1280x1280 output, 16x at
# 1280x720 -- but those are a small share of a sequence whose target video
# alone runs to tens of thousands of rows, and it does not show up as a
# measurable slowdown in practice. Fit is there for when it does.
SHRINK_REENCODE, SHRINK_FAST = "reencode", "fast"
SHRINK_DEFAULT = SHRINK_REENCODE
PHASE1_FIT, PHASE1_FULL = "fit", "full"
PHASE1_DEFAULT = PHASE1_FULL

# Re-encoded copies, keyed by (mod latent identity, kind, target size), so the
# VAE round trip happens once per mod and size rather than once per reference
# per generation. Latents only -- never a pipeline (see _ACTIVE).
_SHRINK_CACHE = collections.OrderedDict()
_SHRINK_CACHE_MAX = 16


def _cache_put(cache, key, value, limit):
    cache[key] = value
    while len(cache) > limit:
        cache.popitem(last=False)
    return value


def _state_option(state_json, key, default, allowed=None):
    """One option out of the panel's serialized selection, validated against
    ``allowed``. Anything missing, unparseable or unknown falls back to the
    default, so an older saved selection keeps working unchanged."""
    try:
        value = json.loads(state_json).get(key, default) if state_json else default
    except Exception:
        return default
    if allowed is not None:
        value = str(value or default).lower()
        return value if value in allowed else default
    return value


def _decode_cthw(pipeline_self, latent):
    """VAE-decode a visual latent to [C, T, H, W] float in [-1, 1], on the CPU."""
    decoded = pipeline_self.vae.decode(latent.to(device=pipeline_self.device, dtype=torch.float32))
    return decoded.float().clamp(-1.0, 1.0)[0].cpu()


def _reencode_smaller(pipeline_self, latent, kind, width, height):
    """Decode, resize the pixels to (width, height), encode again. Returns
    None on any failure, so the caller can fall back to the latent resample.

    Picture mods are rebuilt one latent frame at a time: a stack of stills was
    encoded as separate pictures, and decoding it as a clip would smear them
    into each other."""
    try:
        from models.minimax_h3 import pipeline as h3_pipeline
        key = (tuple(latent.shape), round(float(latent.float().sum()), 3), kind, int(width), int(height))
        hit = _SHRINK_CACHE.get(key)
        if hit is not None:
            _SHRINK_CACHE.move_to_end(key)
            return hit
        if kind == "image":
            parts = []
            for j in range(latent.shape[2]):
                picture = _decode_cthw(pipeline_self, latent[:, :, j:j + 1])[:, :1]
                parts.append(pipeline_self._encode_video(
                    h3_pipeline._resize_video(picture, int(height), int(width))))
            smaller = torch.cat(parts, dim=2)
        else:
            video = _decode_cthw(pipeline_self, latent)
            smaller = pipeline_self._encode_video(h3_pipeline._resize_video(video, int(height), int(width)))
        return _cache_put(_SHRINK_CACHE, key, smaller.to(latent.dtype), _SHRINK_CACHE_MAX)
    except Exception:
        _log("could not re-encode a RefMod at the smaller size, falling back to the latent "
             "resample for this one:\n" + traceback.format_exc())
        return None


def _fit_mod_to_phase_1(pipeline_self, latent, target_width, target_height,
                        relative_size=100.0, kind="image", label=""):
    """The single entry point for phase-1 fitting. Honours "Mods in phase 1"
    (full size = leave it alone) and "Shrink method" (re-encode vs resample)."""
    state = _gen_state(pipeline_self)
    if state.get("phase1_mods", PHASE1_DEFAULT) == PHASE1_FULL:
        if not state.get("_p1_full_logged"):
            state["_p1_full_logged"] = True
            _log("Mods in phase 1: Full size -- mods are not shrunk to phase 1's half canvas "
                 "(sharper, and several times more reference tokens in phase 1)")
        return latent
    if state.get("shrink_method", SHRINK_DEFAULT) == SHRINK_FAST:
        return _fit_latent_to_canvas(latent, target_width, target_height, relative_size, label)
    if latent is None or latent.dim() != 5:
        return latent
    target = _fit_target_cells(latent, target_width, target_height, relative_size)
    if target is None:
        return latent
    new_h, new_w = target
    smaller = _reencode_smaller(pipeline_self, latent, kind,
                                new_w * _VAE_SPATIAL_FACTOR, new_h * _VAE_SPATIAL_FACTOR)
    if smaller is None:
        return _fit_latent_to_canvas(latent, target_width, target_height, relative_size, label)
    _log(f"fitted {label or 'RefMod'} to this phase's canvas (re-encoded): "
         f"{latent.shape[-1]}x{latent.shape[-2]} -> {smaller.shape[-1]}x{smaller.shape[-2]} latent cells")
    return smaller


def _fit_target_cells(latent, target_width, target_height, relative_size=100.0):
    """(new_h, new_w) in latent cells for this canvas, or None to leave the
    latent as it is. Same arithmetic _fit_latent_to_canvas uses, so the two
    shrink methods always land on the same size -- only the resampling
    differs. Keeps the aspect ratio, keeps both axes even for the DiT's 2x2
    patching, and never enlarges."""
    h, w = latent.shape[-2], latent.shape[-1]
    try:
        budget = float(target_width) * float(target_height) * float(relative_size) / 100.0
    except (TypeError, ValueError):
        return None
    current = (h * _VAE_SPATIAL_FACTOR) * (w * _VAE_SPATIAL_FACTOR)
    if budget <= 0 or current <= budget:
        return None
    scale = (budget / current) ** 0.5
    new_h = max(2, int(round(h * scale / 2)) * 2)
    new_w = max(2, int(round(w * scale / 2)) * 2)
    if new_h >= h and new_w >= w:
        return None
    return min(new_h, h), min(new_w, w)


def _should_fit(pipeline_self, target_width, target_height) -> bool:
    """True only while rendering a reduced canvas -- i.e. phase 1 of a
    two-phase run. Single-phase runs and phase 2 are handed the full canvas
    and are deliberately left untouched."""
    full = _gen_state(pipeline_self).get("full_canvas")
    if not full or None in full:
        return False
    try:
        return int(target_width) < int(full[0]) or int(target_height) < int(full[1])
    except (TypeError, ValueError):
        return False


def _fit_latent_to_canvas(latent, target_width, target_height, relative_size=100.0, label=""):
    """Shrink a RefMod latent so it fits the canvas this phase is rendering at.

    Two-phase generation renders phase 1 at half resolution
    (``H3_TWO_PHASE_SCALE``), and every *live* reference is fitted to that
    smaller canvas before being encoded -- `_prepare_image_reference` resizes
    to a pixel budget of ``target_w * target_h * relative_size / 100``, and
    reference videos go through `_resize_video`. A RefMod arrives already
    encoded, so nothing used to fit it: phase 1 got a reference several times
    larger than the frame it was conditioning, costing tokens and sitting at
    a different scale from everything else.

    The latent is resampled on its spatial axes only (time, and the 24
    channels, are untouched), keeping aspect ratio, and **only ever made
    smaller** -- a mod extracted below the canvas is left exactly as it is
    rather than being blown up into detail it never had. Phase 2 and
    single-phase runs pass the full canvas, so a normally-sized mod is
    untouched there.
    """
    if latent is None or latent.dim() != 5:
        return latent
    h, w = latent.shape[-2], latent.shape[-1]
    try:
        budget = float(target_width) * float(target_height) * float(relative_size) / 100.0
    except (TypeError, ValueError):
        return latent
    if budget <= 0:
        return latent
    current = (h * _VAE_SPATIAL_FACTOR) * (w * _VAE_SPATIAL_FACTOR)
    if current <= budget:
        return latent
    scale = (budget / current) ** 0.5
    # keep both axes even: the DiT patchifies the latent in 2x2 cells
    new_h = max(2, int(round(h * scale / 2)) * 2)
    new_w = max(2, int(round(w * scale / 2)) * 2)
    if new_h >= h and new_w >= w:
        return latent
    new_h, new_w = min(new_h, h), min(new_w, w)
    t = latent.shape[2]
    flat = latent.reshape(latent.shape[0] * latent.shape[1], t, h, w)
    resized = torch.nn.functional.interpolate(flat, size=(new_h, new_w), mode="area")
    out = resized.reshape(latent.shape[0], latent.shape[1], t, new_h, new_w).to(latent.dtype)
    _log(f"fitted {label or 'RefMod'} to this phase's canvas: {w}x{h} -> {new_w}x{new_h} latent cells "
         f"({w * _VAE_SPATIAL_FACTOR}x{h * _VAE_SPATIAL_FACTOR}px -> "
         f"{new_w * _VAE_SPATIAL_FACTOR}x{new_h * _VAE_SPATIAL_FACTOR}px)")
    return out


def _enc_item(mod, kind, frame_index, strength):
    """The presentation entry for one RefMod reference, or None when the mod
    carries no encoder frames (extracted before they were stored -- it still
    conditions the DiT, it just gets no prompt label).

    Frames are dimmed toward mid-grey in step with ``strength`` so the text
    encoder is never shown a stronger reference than the DiT receives."""
    if not PROMPT_LABELS_FOR_REFMODS:
        return None
    frames = getattr(mod, "enc_frames", None)
    if frames is None or not frames.shape[0]:
        return None
    try:
        if kind == "image":
            index = min(frame_index, frames.shape[0] - 1)
            chosen, stamps = frames[index:index + 1], None
        else:
            chosen = frames
            times = list(getattr(mod, "enc_times", []) or [])
            stamps = times[:chosen.shape[0]] if len(times) >= chosen.shape[0] else None
        if strength < 1.0:
            chosen = chosen * strength + 0.5 * (1.0 - strength)
        item = {"type": kind, "frames": chosen.clone()}
        if kind == "video" and stamps:
            item["timestamps"] = stamps
        return item
    except Exception:
        _log("could not build a RefMod's prompt entry:\n" + traceback.format_exc())
        return None


def _enc_as_still(enc):
    """Re-label a video mod's prompt entry as a still picture, keeping only
    its first frame. Used when a video-kind RefMod ends up on the image
    reference path (image / single-frame output): the DiT then receives one
    still latent, so the text encoder must be shown one still too -- labelled
    "<Picture N>", not "<Video N>", or the prompt would address something
    that is not there."""
    if not isinstance(enc, dict) or enc.get("type") != "video":
        return enc
    frames = enc.get("frames")
    if frames is None or not getattr(frames, "shape", (0,))[0]:
        return None
    return {"type": "image", "frames": frames[:1].clone()}


def _present_refmod(presentation, sentinel) -> None:
    """Append this mod's prompt entry, so the text encoder sees it and the
    prompt can address it as "<Picture N>" / "<Video N>" / "<Audio N>" --
    exactly what a live reference gets. Without it the mod's latent still
    conditions the DiT, but nothing in the text stream points at it, so H3's
    own prompt structure ("<Subject 1> is the violinist from <Picture 1>")
    has nothing to bind to."""
    if not PROMPT_LABELS_FOR_REFMODS or presentation is None or sentinel.enc is None:
        return
    try:
        presentation.append(sentinel.enc)
    except Exception:
        _log("could not add a RefMod's prompt entry:\n" + traceback.format_exc())


def _qwen_frames_from_cthw(video: torch.Tensor) -> torch.Tensor:
    """[C, T, H, W] in [-1, 1] -> [T, H, W, 3] in [0, 1]; the same conversion
    pipeline.py's own _qwen_frames() applies before handing a live reference
    to the Qwen3-VL text/vision encoder."""
    return video.permute(1, 2, 3, 0).add(1.0).mul(0.5).clamp(0.0, 1.0).float().cpu()


def _encode_ref_image(pipeline_self, video_cthw: torch.Tensor) -> torch.Tensor:
    """[C, 1, H, W] pixel tensor -> [1, 24, 1, H, W] VAE latent (cpu)."""
    return pipeline_self._encode_video(video_cthw)


def _encode_ref_video(pipeline_self, video_cthw: torch.Tensor) -> torch.Tensor:
    """[C, T, H, W] pixel tensor -> [1, 24, T', H, W] VAE latent (cpu).
    Frame count is snapped to the VAE's causal 4k+1 grid first."""
    t = video_cthw.shape[1]
    valid_t = core.snap_to_causal_grid(t)
    if valid_t != t:
        video_cthw = video_cthw[:, :valid_t]
    return pipeline_self._encode_video(video_cthw)


def _encode_ref_audio(pipeline_self, waveform: torch.Tensor) -> torch.Tensor:
    """[1, 2, samples] waveform tensor -> [1, 32, 2, T] audio-VAE latent (cpu).
    Uses the pipeline's own bound _encode_audio() (device/dtype handling
    identical to a live audio reference, see pipeline.py's _encode_audio)."""
    return pipeline_self._encode_audio(waveform)


def _run_extract_audio_job(pipeline_self, spec: dict, status) -> None:
    """Audio-mod extraction -- entirely separate from the image/video path
    above, since an audio VAE latent [1, 32, 2, T] (channels x stereo x
    time) is structurally incompatible to stack alongside a visual latent
    [1, 24, T, H, W]. Audio mods are always full-fidelity ("encode"-only --
    there's no spatial grid to pool for audio, so "training" mode's
    compression concept doesn't apply)."""
    name = storage._sanitize_relpath(spec.get("name") or "my_concept").replace(os.sep, "/")
    concept_type = spec.get("concept_type", "generic")
    audio_path = spec.get("audio_path")
    latent_frames = int(spec.get("latent_frames", 16))
    multiplier = max(1, int(spec.get("multiplier", 1)))
    max_tokens = int(spec.get("max_tokens", 5120))
    description = str(spec.get("description", "") or "")
    save = bool(spec.get("save", True))

    if not audio_path:
        raise ValueError("RefMod extraction: no reference audio provided.")
    if not _has_audio_vae(pipeline_self):
        raise ValueError(
            "RefMod extraction: this model has no audio VAE, so it cannot encode an audio mod. "
            "P-H3-Image generates still images only -- pick a MiniMax H3 Ref2VA or FL2VA model "
            "above to extract an audio mod (the mod will still be usable wherever audio is).")

    # The Extract UI's "duration to use (seconds)" slider always talks to this
    # function in terms of the shared "latent_frames" spec key (same one
    # video extraction uses), converted via plugin.py's video-domain
    # seconds<->latent_frames formulas. That round-trips back to the
    # original seconds value correctly regardless (it's the same formula
    # inverted), even though "latent_frames"/"4 pixel frames per latent
    # frame" has no real meaning for audio -- the audio VAE's own,
    # completely different rate (40 latents/s, see AUDIO_LATENTS_PER_SECOND
    # in plugin.py) only comes into play once the *real* audio latent gets
    # produced below, for the token-budget and duration-reporting math.
    target_px = (latent_frames - 1) * 4 + 1 if latent_frames > 1 else 1
    target_seconds = target_px / FPS_ASSUMED_FOR_DURATION_ESTIMATE

    status(f"H3 RefMod: loading audio reference (up to ~{target_seconds:.1f}s, mode=encode -- "
          f"audio mods are always full-fidelity)")
    try:
        import soundfile as sf
        full_seconds = sf.info(audio_path).frames / sf.info(audio_path).samplerate
        if full_seconds > target_seconds + 0.15:
            status(f"H3 RefMod: this file is ~{full_seconds:.1f}s long, but only the first "
                  f"~{target_seconds:.1f}s (set by 'Reference duration to use' above) will be "
                  f"used -- raise that slider before extracting if you want more of it kept.")
    except Exception:
        pass
    waveform = storage.load_audio_waveform(audio_path, max_seconds=target_seconds)
    duration = waveform.shape[-1] / storage.AUDIO_SAMPLE_RATE
    status(f"H3 RefMod: encoding audio reference (~{duration:.1f}s)")

    latent = _encode_ref_audio(pipeline_self, waveform).to(torch.float16)
    if latent.dim() != 4 or latent.shape[1] != 32 or latent.shape[2] != 2:
        raise ValueError(f"Expected a MiniMax H3 audio-VAE latent [1,32,2,T], got {tuple(latent.shape)}.")

    if multiplier > 1:
        latent = latent.repeat(1, 1, 1, multiplier)

    requested_t = latent.shape[-1]
    if max_tokens > 0:
        latent, budget_messages = core.fit_audio_token_budget(latent, max_tokens, name)
        for msg in budget_messages:
            status(f"H3 RefMod: {msg}")
    total_t = latent.shape[-1]
    if total_t < requested_t:
        req_sec = requested_t / AUDIO_LATENTS_PER_SECOND
        got_sec = total_t / AUDIO_LATENTS_PER_SECOND
        status(f"H3 RefMod: token budget ({max_tokens}) cut this mod short -- requested "
              f"~{req_sec:.1f}s worth of frames ({requested_t}), saved ~{got_sec:.1f}s "
              f"({total_t}). Raise 'Max tokens' (Advanced) to keep more of the requested duration.")

    mod = core.H3RefMod(
        name=storage._split_folder(name)[1], kind="audio", latent=latent, latent_t=total_t, mode="encode",
        source="audio", source_shape=f"{latent.shape[1]}x{latent.shape[2]}x{requested_t}",
        pool=f"full-fidelity (~{duration:.1f}s requested)",
        optimize_steps=0,
        tags=["audio"] + ([f"x{multiplier} repeat"] if multiplier > 1 else []),
        description=description, concept_type=concept_type,
    )
    if save:
        path = mod.save(storage.mod_path(name))
        status(f"H3 RefMod '{name}' saved: {mod.token_count} tokens, audio -> {path}")
    else:
        status(f"H3 RefMod '{name}' extracted ({mod.token_count} tokens) but not saved (save=false)")


def _run_extract_job(pipeline_self, spec: dict, set_progress_status=None) -> None:
    if isinstance(spec, str):
        spec = json.loads(spec)

    def status(msg):
        _log(msg)
        if set_progress_status is not None:
            try:
                set_progress_status(msg)
            except Exception:
                pass

    name = storage._sanitize_relpath(spec.get("name") or "my_concept").replace(os.sep, "/")
    mode = core.normalize_mode(spec.get("mode", "training"))
    concept_type = spec.get("concept_type", "generic")
    image_paths = [p for p in (spec.get("image_paths") or []) if p]
    # "video_paths" is the current, unlimited list form. The older
    # "video_path"/"video_path2" pair is still accepted so specs saved by
    # (or queued from) an earlier version keep working unchanged.
    video_paths = [p for p in (spec.get("video_paths") or []) if p]
    if not video_paths:
        video_paths = [p for p in (spec.get("video_path"), spec.get("video_path2")) if p]
    audio_path = spec.get("audio_path") or None
    ref_resolution = int(spec.get("ref_resolution", 1024))
    # Long edge of the frames shown to Qwen3-VL (the <Picture N> channel).
    # 0 / missing = the module default, which is live-reference parity.
    enc_resolution = int(spec.get("enc_resolution", 0)) or core.ENC_MAX_EDGE
    pool_h = int(spec.get("pool_h", 16))
    pool_w = int(spec.get("pool_w", 16))
    latent_frames = int(spec.get("latent_frames", 16))
    identity = int(spec.get("identity", 500))
    multiplier = max(1, int(spec.get("multiplier", 1)))
    max_tokens = int(spec.get("max_tokens", 5120))
    description = str(spec.get("description", "") or "")
    save = bool(spec.get("save", True))
    remove_background_images_ref = int(spec.get("remove_background_images_ref", 0) or 0)

    if audio_path:
        if image_paths or video_paths:
            raise ValueError(
                "RefMod extraction: audio can't be combined with image/video sources in the same "
                "mod -- an audio VAE latent [1,32,2,T] and a visual latent [1,24,T,H,W] are "
                "structurally incompatible to stack together. Extract them as separate mods.")
        _run_extract_audio_job(pipeline_self, spec, status)
        return

    if not image_paths and not video_paths:
        raise ValueError("RefMod extraction: no reference image(s) or video provided.")

    pool_warning = core.identity_training_pool_warning(concept_type, mode, pool_h, pool_w)
    if pool_warning:
        status(f"H3 RefMod: warning: {pool_warning}")

    status(f"H3 RefMod: loading {len(image_paths)} image(s)"
           + (f" + {len(video_paths)} video(s)" if video_paths else "") + f" (mode={mode})")

    rembg_session = None
    if remove_background_images_ref and image_paths:
        try:
            rembg_session = storage.new_rembg_session()
        except Exception as e:
            status(f"H3 RefMod: could not initialize background removal ({e!r}); "
                  f"continuing with backgrounds kept")
            remove_background_images_ref = 0

    sources = []  # list of (cthw_tensor, is_video)
    for i, p in enumerate(image_paths):
        from PIL import Image
        with Image.open(p) as img:
            img = img.copy()
        if remove_background_images_ref:
            status(f"H3 RefMod: removing background from image {i + 1}/{len(image_paths)}")
            img = storage.remove_background_from_image(img, session=rembg_session)
        sources.append((storage.pil_to_cthw(img), False))
    for vp in video_paths:
        video = storage.load_video_cthw(vp, max_frames=max(64, latent_frames * 8))
        # Take a CONTIGUOUS prefix matching the requested duration, for both modes -- not a
        # sparse sample spread across the whole clip. The old encode-mode behavior picked
        # `latent_frames` frames evenly spaced across the *entire* source video, then handed
        # them to the causally-compressing video VAE as if they were sequential -- the VAE has
        # no idea they were sparse, so it compresses them as a ~1-2s clip regardless of how
        # long a span they were actually pulled from, silently breaking the "duration to use"
        # slider's promise. Truncating up front instead keeps the number honest in both modes.
        target_px = (latent_frames - 1) * 4 + 1 if latent_frames > 1 else 1
        if video.shape[1] > target_px:
            video = video[:, :target_px]
        sources.append((video, video.shape[1] > 1))

    canvas = None
    if mode == "encode" and len(sources) > 1:
        c, t0, h0, w0 = sources[0][0].shape
        scale = min(1.0, ref_resolution / min(h0, w0))
        canvas = (max(32, round(w0 * scale / 32) * 32), max(32, round(h0 * scale / 32) * 32))

    pool_grid = None
    if mode == "training":
        c, t0, h0, w0 = sources[0][0].shape
        pool_grid = core.aspect_grid(pool_h, pool_w, h0 / w0)
        if pool_grid != (pool_h, pool_w):
            status(f"pooled grid {pool_h}x{pool_w} -> {pool_grid[0]}x{pool_grid[1]} to match source aspect")
    gh, gw = pool_grid if pool_grid is not None else (pool_h, pool_w)

    # Extraction runs *before* the original generate(), so the pipeline's own
    # _configure_tiling() has not run in this call -- on the very first task
    # after a model load the VAE is still untiled, and a large source (a wide
    # panorama, a 2048-short-edge photo) can exhaust VRAM in one encode.
    # Enabling it here is exactly what generate() does a moment later, and is
    # harmless when it is already on.
    try:
        pipeline_self._configure_tiling(None)
    except Exception as e:
        _log(f"could not enable VAE tiling before encoding ({e!r}); continuing untiled -- "
             f"a very large reference image may run out of VRAM")

    frames = []
    n_img = n_vid = 0
    source_shapes = []
    enc_frames, enc_times, enc_layout = [], [], core.ENC_LAYOUT_STILLS
    for i, (src, is_video) in enumerate(sources):
        label = f"ref {i + 1}/{len(sources)} ({'video' if is_video else 'image'})"
        status(f"H3 RefMod: encoding {label}")
        if mode == "encode":
            src = storage.resize_cthw(src, ref_resolution, canvas)
        else:
            src = storage.resize_cthw(src, ref_resolution, None)
        src = storage.ensure_min_size(src)
        if is_video and src.shape[1] > 1:
            z = _encode_ref_video(pipeline_self, src)
        else:
            z = _encode_ref_image(pipeline_self, src[:, :1])
        if z.dim() != 5 or z.shape[1] != 24:
            raise ValueError(f"Expected a MiniMax H3 video-VAE latent [1,24,T,H,W], got {tuple(z.shape)}.")
        source_shapes.append(f"{z.shape[2]}x{z.shape[3]}x{z.shape[4]}")

        # Keep a few pixels for the text encoder, so this mod can earn a
        # "<Picture N>" / "<Video N>" label in the prompt later (see
        # core.encode_enc_frames). Taken from the same resized source the VAE
        # just saw, and converted to Qwen's [T, H, W, 3] 0..1 convention --
        # the exact thing pipeline.py's own _qwen_frames() produces for a
        # live reference.
        if is_video and src.shape[1] > 1:
            enc_layout = core.ENC_LAYOUT_CLIP
            # two frames a second, the rate Wan2GP samples a live reference
            # video at for the encoder
            picks, cursor = [], 0.0
            while round(cursor) < src.shape[1]:
                if not picks or round(cursor) > picks[-1]:
                    picks.append(round(cursor))
                cursor += FPS_ASSUMED_FOR_DURATION_ESTIMATE / 2
            picks = picks[:core.ENC_MAX_CLIP_FRAMES]
            enc_frames.append(_qwen_frames_from_cthw(src[:, picks]))
            enc_times.extend(p / FPS_ASSUMED_FOR_DURATION_ESTIMATE for p in picks)
        else:
            enc_frames.append(_qwen_frames_from_cthw(src[:, :1]))
            enc_times.append(float(len(enc_times)))

        if mode == "encode":
            pooled = z.to(torch.float16)
        else:
            pool_t = min(latent_frames, z.shape[2]) if is_video else 1
            pooled = core.pool_latent(z, pool_t, gh, gw).to(torch.float16)
            if identity > 0:
                status(f"H3 RefMod: refining identity for {label} ({identity} steps)")
                pooled = core.optimize_latent(pooled, z.float(), steps=identity, progress_every=100)
        frames.append(pooled)
        if is_video:
            n_vid += 1
        else:
            n_img += 1

    latent = torch.cat(frames, dim=2)
    if multiplier > 1:
        latent = latent.repeat(1, 1, multiplier, 1, 1)
    requested_t = latent.shape[2]
    if max_tokens > 0:
        latent, budget_messages = core.fit_token_budget(latent, max_tokens, name)
        for msg in budget_messages:
            status(f"H3 RefMod: {msg}")

    total_t = latent.shape[2]
    if total_t < requested_t:
        req_sec = ((requested_t - 1) * 4 + 1 if requested_t > 1 else 1) / FPS_ASSUMED_FOR_DURATION_ESTIMATE
        got_sec = ((total_t - 1) * 4 + 1 if total_t > 1 else 1) / FPS_ASSUMED_FOR_DURATION_ESTIMATE
        status(f"H3 RefMod: token budget ({max_tokens}) cut this mod short -- requested "
              f"~{req_sec:.1f}s worth of frames ({requested_t}), saved ~{got_sec:.1f}s "
              f"({total_t}). Raise 'Max tokens' (Advanced) or lower the ref resolution/pool "
              f"grid to keep more of the requested duration.")
    kind = "video" if n_vid > 0 else "image"  # NOT total_t > 1: several still images
                                              # stacked together (n_vid==0) still form
                                              # multiple independent *image* references,
                                              # not a multi-frame video, even though the
                                              # underlying latent has more than one frame.
    px_w, px_h = latent.shape[4] * 16, latent.shape[3] * 16
    mod = core.H3RefMod(
        name=storage._split_folder(name)[1], kind=kind, latent=latent, latent_h=latent.shape[3], latent_w=latent.shape[4],
        latent_t=total_t, mode=mode,
        enc_frames=(torch.cat(enc_frames) if enc_frames else None),
        enc_times=enc_times, enc_layout=enc_layout,
        enc_fps=(FPS_ASSUMED_FOR_DURATION_ESTIMATE if enc_layout == core.ENC_LAYOUT_CLIP else 0.0),
        # A clip stores up to ENC_MAX_CLIP_FRAMES views, so it keeps the
        # smaller per-frame cap; a still spends its whole budget on one frame.
        enc_max_edge=(min(enc_resolution, core.ENC_MAX_EDGE_CLIP)
                      if enc_layout == core.ENC_LAYOUT_CLIP else enc_resolution),
        source="stack" if len(frames) > 1 else ("video" if n_vid else "image"),
        source_shape=" +".join(source_shapes),
        pool=(f"full-res {px_w}x{px_h}px (short-edge cap {ref_resolution}px)" if mode == "encode"
              else f"{total_t}x{gh}x{gw}"),
        optimize_steps=identity if mode == "training" else 0,
        tags=[f"{n_img} img, {n_vid} vid"] + ([f"x{multiplier} repeat"] if multiplier > 1 else [])
             + (["background removed"] if remove_background_images_ref else []),
        description=description, concept_type=concept_type,
    )

    if save:
        path = mod.save(storage.mod_path(name))
        status(f"H3 RefMod '{name}' saved: {mod.token_count} tokens, {kind}/{mode} -> {path}")
    else:
        status(f"H3 RefMod '{name}' extracted ({mod.token_count} tokens) but not saved (save=false)")
