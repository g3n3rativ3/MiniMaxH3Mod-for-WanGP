# MiniMax H3 RefMods -- a Wan2GP plugin

No-training "reference mods" for MiniMax H3 **Ref2VA**: compress an image or
video reference into a small `.safetensors` file once, then reuse it in later
generations at any strength -- without re-encoding the original picture/clip
every time, and without needing to keep the original file around at all.

This is a port of the idea and math from
[ComfyUI-MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod)
(MIT License, (c) 2026 Luisa/luisacaotica) onto [Wan2GP](https://github.com/deepbeepmeep/Wan2GP),
which already ships its own native MiniMax H3 implementation using the exact
same 24-channel video VAE. `core.py` in this plugin is close to a direct port
of that project's `core.py` (which has no ComfyUI-specific code at all, so it
travels almost unchanged); everything else (storage, the UI, and the
generation hooks) is new, written specifically for Wan2GP's plugin API and
its own `MiniMaxH3Pipeline`.

**Mods made by either tool are interchangeable** -- they're the same VAE
latent in the same `.safetensors` layout, so a mod extracted in ComfyUI can be
dropped into `loras/refmods_plugin/minimax_h3/` here and used directly, and vice versa.

## Two ways to use RefMods

**Recommended: the inline panel on Wan2GP's own Media Generator page.** Once
a MiniMax H3 Ref2VA model is selected there, an extra **"MiniMax H3 RefMods
(inline)"** accordion appears (near the LoRAs Multipliers field). Pick up to
9 image + 2 video mods with their two dials each and hit *that page's own*
Generate button as usual -- every native field (resolution category/budget,
frame count and its duration in seconds, steps, sampler, the full
attention-mode list, memory profile, FPS override, output filename
template, text encoder/VAE variant, DiT priority, LoRAs, sliding window --
everything) works completely unchanged, because none of it is duplicated:
this plugin only adds the RefMod picker itself, on the same page. See "How
the inline panel works" below for the mechanism and its one caveat.

**Alternative: this plugin's own Extract / Library / Generate tab.** Useful
if you'd rather not touch the main form, or want a second, independent
generation queue. Its Generate section covers the fields people tune most
often directly, plus a **Sync from the main form** button that copies every
other current setting from the Media Generator tab in one click.

Either way, extraction always happens from this plugin's own **Extract**
tab.

## Why a reference mod at all

MiniMax H3's reference path (`Ref2VA`) works by VAE-encoding your reference
image/video, patchifying it, and letting every block of the transformer
attend to those tokens. A full-resolution video reference is expensive: it
can contribute thousands of tokens *every single generation*. A RefMod is the
same reference, saved once:

- **`training` mode (default)**: the encode is average-pooled down to a tiny
  grid (e.g. 16x16 = 64 tokens/frame) and optionally refined with a few
  gradient steps against the full encode (a handful of seconds, no diffusion
  model involved -- this is the only "training" happening anywhere). Cheap,
  carries concept/style/motion well, softer on fine identity at small grids.
- **`encode` mode**: the full-resolution VAE encode is kept as-is (same cost
  as a live reference, but you only pay the encode once and can reuse it
  forever). Best for identity/character fidelity.

At generation time the saved latent is handed back into the exact same
reference-conditioning path a live image/video reference would use, so it
goes through the same attention machinery -- only the token count changes.

## Installation

1. Copy this whole folder into your Wan2GP `plugins/` directory, e.g.:
   `plugins/wan2gp-minimax-h3-refmod/`
2. Start Wan2GP, open the **Plugins** tab, enable **MiniMax H3 RefMods**,
   save settings, and restart Wan2GP (standard Wan2GP plugin flow).
3. A new **MiniMax H3 RefMods** tab appears with three sections: **Extract**,
   **Library**, and **Generate**.

No extra Python dependencies beyond what Wan2GP already ships (torch,
safetensors, numpy, Pillow). `requirements.txt` only lists an optional video
decoding backend as a nice-to-have.

You may notice two extra, normally-empty text boxes named "RefMods selection
(managed by the MiniMax H3 RefMods plugin -- leave blank)" and "RefMod
extraction job (...)" under **Custom Settings** on Wan2GP's own Media
Generator tab whenever a MiniMax H3 Ref2VA model is selected. That's
expected -- see "How the injection actually works" below for why they exist.
Leave them blank; this plugin's own Extract/Generate buttons fill them in on
submission.

## Using it

Before extracting or generating, you can click **Check setup for this
model** (next to the model dropdown, in this plugin's own tab) to confirm
the plugin's hooks are actually active for the model you selected -- it
reports whether the pipeline patch loaded correctly and whether that model
declares the two `custom_settings` ids RefMods rely on. If either check
fails, extraction/generation will silently fall back to a normal render
instead of doing what you asked, with nothing else in the log to explain why
-- so this is worth a quick check the first time, or after updating Wan2GP.

### The inline panel (Media Generator page)

Select a MiniMax H3 Ref2VA model, then open the **"MiniMax H3 RefMods
(inline)"** accordion. Pick mods, set strength/influence/copies, optionally a master
retention and a curve, then just use the page's own Generate button --
nothing else to configure, nothing else changes. Selections here apply
immediately and don't require a separate "Apply" step, and don't affect
anything if a non-MiniMax-H3 model is selected instead.

### Extract

Upload one or more reference images and/or up to two reference videos (the
same "Use Two Reference Videos" input MiniMax H3 Ref2VA natively supports),
name the mod, pick `training` or `encode` mode, and hit **Extract & Save
RefMod**. Every reference you provide -- images and video(s) alike -- gets
encoded and stacked into this one mod file. This briefly runs as a real
(near-instant) generation task on the MiniMax H3 Ref2VA model you selected,
so it can reuse that model's already-loaded VAE instead of this plugin
trying to load weights on its own. **You will see the normal generation
progress bar for a few seconds and then no video will appear -- that's
expected.** The mod was still saved; check the status box under the button,
or the Library tab, to confirm.

**Mode is the single most consequential choice here** -- it controls what
actually ends up in the saved tensor, unlike the metadata-only fields below:
- **`encode`**: the full VAE-encoded latent is kept as-is, at full fidelity
  -- identical to what a live reference would produce. Best for a person's
  precise face/identity. Bigger file, more tokens spent at generation time
  (same cost as a live reference), and the "Identity refinement steps"
  option (Advanced) is ignored -- there's nothing left to refine.
- **`training`**: the latent is average-pooled down to a tiny grid (the
  "Pool grid" sliders, Advanced) and optionally refined with a few hundred
  gradient steps against the full encode ("Identity refinement steps",
  Advanced -- optimizing only the small saved latent's own values, no model
  weights involved). Pooling is genuinely lossy: fine detail (eyes, nose,
  mouth proportions) gets averaged away, which is fine for a general
  concept/style/pose but is exactly what causes a specific face to drift
  toward a generic "chubbier/older" look -- hence the live warning under the
  pool grid sliders when `concept_type=identity` is combined with a small
  grid. Smaller file, fewer tokens at generation time.

**Reference duration to use (seconds) -- video AND audio** shows and sets
this directly in real seconds of the source (0.1s steps) rather than the
abstract "latent frames" count the underlying extraction actually works in
-- so if your video (or audio) is 4 seconds long, you can just drag the
slider to 4.0s instead of guessing what frame-count number that
corresponds to. **This one slider bounds both video-kind and audio-kind
extraction** -- there's no separate audio duration control, and it defaults
to a short, video-sized value (2.5s), so double-check it before extracting
audio: a live warning appears next to the audio upload field if the
uploaded file is longer than the current setting, since leaving it at
default silently keeps only the first few seconds of a longer recording
(functionally fine if just the voice's timbre matters, since even a couple
of seconds usually carries that, but not what you asked for if you wanted
the whole clip). It goes up to 14.9s -- MiniMax H3 Ref2VA's own 15-second
reference cap works out to about 90 latent frames once the video VAE's
causal 4:1 temporal compression is accounted for (verified: 90 latent
frames ≈ 357 pixel frames ≈ 14.9s at 24fps; the next notch up would already
be over 15s) -- and audio has its own, separately-verified 15s cap too (see
"Audio RefMods" below). This is a **shared** budget within each kind: if a
generation combines two video-kind mods (or two audio-kind mods), their
durations *add together* against that kind's own 15s ceiling, so a single
mod extracted near 14.9s leaves no room for a second one of the same kind
alongside it -- the live counter (Generate tab / inline panel) always shows
the real total for whatever's currently selected, per kind.

A source video always contributes a **contiguous** clip from its start,
matching the slider as closely as the video VAE's own frame grid allows --
in both modes. (An earlier version of this plugin sampled `encode` mode's
frames sparsely across the *entire* source video instead of a contiguous
prefix; the video VAE has no idea a "frame" was pulled from 8 seconds in
rather than 0.3 seconds in, so it compressed the scattered sample as if it
were a real, short, sequential clip -- silently breaking the slider's
promise. Fixed.) Audio extraction takes a contiguous clip from its start
the same way.

Two things can still make the *saved* mod end up shorter than what you
asked for -- extraction always tells you plainly when this happens, with
the requested vs. actual duration:
- In `training` mode, the slider is a **ceiling, not a guarantee**: pooling
  can't invent seconds the source video didn't produce enough of once
  VAE-compressed, so a short source video ends up shorter than requested no
  matter how high the slider is set. (Doesn't apply to audio -- there's no
  `training` mode for it.)
- **`Max tokens`** (Advanced, defaults to 65536 -- unlocked, so it stays out
  of the way for most extractions) applies *after* encoding, and `encode`
  mode at a high "Ref resolution" can still burn through even that: a
  1024px `encode`-mode video ref costs 1024 tokens per frame, so 65536
  tokens fits about 64 frames (~10.6s). Past that point -- or with a lower
  budget set deliberately -- the mod still gets saved, just shorter. Audio
  costs far fewer tokens per frame (2, stereo) so this is rarely the
  binding constraint for it -- the duration slider itself usually is.

**Automatic background removal (optional).** Same "Automatic Removal of
Background behind People or Objects in Reference Images" toggle Wan2GP's own
Media Generator form offers for reference images -- same `rembg` call and
alpha-matting parameters, so a mod extracted with this on looks consistent
with a live reference image processed the same way. Defaults to **Keep
Backgrounds behind all Reference Images**. Only applies to the reference
image(s), not to reference videos, matching Wan2GP's own behavior. Applied
in pixel space before encoding, so it works the same in both `training` and
`encode` mode.

**`keyword - description` and `Concept type`** (under Advanced) are the
opposite of Mode: **pure metadata with no effect on generation whatsoever**.
Nothing in a mod file is ever read by the model automatically -- MiniMax
H3's Ref2VA path has no image-embedding / CLIP-Vision-style channel to hang
an automatic clue off of, so text typed into your prompt is the only
channel that actually reaches the model. They only become useful through
the Library tab's **Build Prompt Hint** tool (or by copying them into your
prompt yourself):
- `keyword - description`, written the same way you'd write a LoRA training
  caption, is the text that gets used.
- `Concept type` just prefixes it in that output (e.g.
  `identity: ginger woman, tattooed neck`), the same way the original
  ComfyUI pack's loader does -- and also drives the live pool-grid warning
  mentioned above.

### Audio RefMods

MiniMax H3 Ref2VA also supports up to 2 **direct** audio references ("Use
one/two audio references", flags `A`/`B`) -- distinct from "Use
reference-video soundtrack(s)" (flag `K`), which extracts audio *from* a
reference video rather than taking a standalone audio file. This plugin
covers the direct case with its own mod kind.

**Extracting one.** Upload a file in the **Reference audio** field on the
Extract tab -- it can't be combined with image/video sources in the same
mod (an audio VAE latent `[1, 32, 2, T]`, channels x stereo x time, is
structurally incompatible to stack alongside a visual one
`[1, 24, T, H, W]`); providing both is refused with a clear error rather
than silently mixed or dropped. Audio mods are always extracted at full
VAE fidelity -- there's no spatial grid to pool the way image/video mods
can in `training` mode, so `Mode` above the upload fields doesn't apply to
audio at all. There's no separate audio duration control -- see "Reference
duration to use" above; a live warning appears next to the upload field if
the file is longer than the current setting, since that setting defaults
to a short, video-sized value (2.5s). `Max tokens` and `Repeat multiplier`
apply as for image/video, just with the audio VAE's own, exact conversion
rate (40 latents/second at 32kHz, verified against
`components/audio_autoencoder.py`'s own docstring -- not an fps-based
estimate the way the video duration figure is).

**Using one.** Same as image/video RefMods: pick it in an "Audio Mod 1/2"
slot (Generate tab or the inline panel) and it goes straight into
`audio_guide`/`audio_guide2`, one mod per native slot, the same two slots
"Use one/two audio references" itself uses -- so at generation time it's
indistinguishable from having recorded that exact audio and uploaded it
live. If the current generation already has "Use reference-video
soundtrack(s)" turned on, audio-kind RefMods are skipped with a clear log
message rather than silently overwritten -- the two features read the same
two underlying slots for genuinely different purposes and can't share them
in one generation.

The live reference-budget counter tracks audio the same way it tracks
images and video, as a third, **separate** 15-second budget (video and
audio each have their own native cap -- they don't share one).

### Library

Lists every saved mod (name, kind, mode, token count, file size, description)
read straight from disk. Delete mods you no longer need. Mods live in
`loras/refmods_plugin/minimax_h3/` at the root of your Wan2GP install.

**Subfolders.** You can organise mods into any folder structure you like
inside that directory -- `characters/`, `characters/voices/`, `styles/`,
however deep you want. Every mod picker (this tab, the plugin's own
Generate tab, and the inline panel on the Media Generator page) has a
**Folder** dropdown above the rows listing every subfolder found, plus
`(all folders)` to see everything at once and `(main folder only)` to see
just the top level -- picking `(all folders)` is how you get back out of a
subfolder. Mods inside a subfolder are named by their relative path
(`characters/tanya`), which is what you'd type into the Delete field or use
anywhere else a mod name is expected.

**Mods from different folders can be combined freely in one generation.**
The Folder dropdown only changes what the pickers *offer* -- anything
already selected stays selected and stays listed, even after you browse
somewhere else. So the normal workflow works: browse to `characters`, pick
a face, browse to `voices`, pick a voice, and both are still armed when you
hit Generate.

To put a mod in a subfolder, either drop the `.safetensors` file there
yourself, type a path into the Extract tab's **Mod name** field
(`characters/tanya` -- the folder is created automatically), or use the
rename tool below to move an existing one. Path components are sanitized
the same way plain names always were, and `..` segments are dropped, so a
mod can never be written outside the RefMods directory.

**Fix classification.** Mods extracted purely from several still images (no
video source) were, before this fix, wrongly saved as `video` kind whenever
more than one image was stacked together into the same mod -- because the
underlying latent ends up with more than one frame either way, and the
original logic used "more than one frame" as its only signal instead of
checking whether any of the sources was an actual video. A `video`-kind mod
gets injected as *one* temporal/motion reference (through one of only 2
video slots), while several still images should really be *several*
independent identity references (through the 9-image path) -- so a
misclassified mod could both waste a scarce video slot and get
misinterpreted as a mini "animation" between unrelated photos instead of
several separate looks at the same subject. Click **Fix classification** to
rescan every saved mod's own extraction record and correct this in place --
only the `kind` label changes, the latent data itself is never touched, and
it's safe to run repeatedly (already-correct mods are left alone). New
extractions made with this version already classify correctly from the
start.

**Rename, move, or edit a mod's description.** Pick a mod from the dropdown,
click **Load** to pull its current path/description into the two text boxes
below, edit either one, then **Save changes**. Renaming re-saves the file
under the new name and removes the old one (refused if a mod with that name
already exists, so you never lose one by accident) -- the latent data is
byte-for-byte untouched either way. Typing a plain name keeps the mod in
whatever folder it's currently in (rather than yanking it back to the main
folder, which is almost never what editing a name means); typing a path
(`characters/tanya`) moves it there, creating the folder if needed; and a
leading `/` moves it back to the main folder. Both fields are plain editable
text boxes, so clicking into one and selecting the text (double/triple-click,
or Ctrl+A) then Ctrl+C copies it like any other text on the page -- no
separate copy button needed.

### Generate (this plugin's own tab)

**A large banner at the top of this tab points you to the Media Generator
tab's inline panel instead** -- see "Two ways to use RefMods" near the top
of this document. This tab is kept as a simpler, self-contained fallback.

A generation form covering the fields people tune most often: prompt,
resolution, number of frames, seed, number of inference steps, flow shift,
sampler, reference-image pixel budget, and up to 9 image-kind + 2 video-kind
RefMod slots (mod + strength
+ influence + copies), plus a master **retention** dial and an optional
strength **curve** under a small accordion. An **Advanced Mode** accordion
adds:

- **LoRAs** -- pick from the LoRAs installed for the selected model, plus a
  multipliers text field (same syntax as the main form).
- **Steps Skipping** -- Spectrum Feature Forecasting / First Block Cache,
  with the threshold and starting-percentage controls.
- **Sliding Window** -- window size / overlap, used automatically once the
  frame count needs more than one window.
- **Attention** -- override attention backend (e.g. Sol-Attn) and its Start
  Tau sparsity dial.

Click **⟲ Sync from the main form** first to copy every other current
setting from Wan2GP's own Media Generator tab (for whichever model is
selected there) as your starting point -- including anything this panel
doesn't have a dedicated widget for (audio references, live reference
images/video, output filename template, memory profile, text encoder/VAE
variant, category/resolution budget as a single string, etc.). Whatever you
don't sync or override here still gets a valid value from that model's own
factory defaults before submission, so nothing is ever left unset -- though
if you want every native field editable as its own widget rather than
inherited from a snapshot, the inline panel above is the better fit.

## How the inline panel works (and its one caveat)

Wan2GP's own "Custom Settings" fields (the channel this plugin uses to carry
a RefMod selection to the pipeline, see below) are auto-built from a model's
definition but never given a stable `elem_id`, so a plugin cannot bind its
own rich widgets to them directly -- there is no way to make the inline
panel's mod pickers *be* one of those fields. Instead:

- The panel is injected via `insert_after("loras_multipliers", ...)` -- the
  only elem_id Wan2GP's plugin docs guarantee is present on (almost) every
  model's form, so the panel can be added once, at UI-build time, without
  needing per-model wiring.
- Visibility is handled separately, by binding to a hidden text component
  Wan2GP itself already updates on every model switch. Note that Wan2GP
  hands plugins their requested components out of `generate_media_tab`'s
  own `locals()`, so the key is the Python **variable** name
  (`model_choice_target`) -- *not* its elem_id
  (`wangp_model_choice_target`), which is what an earlier version of this
  plugin wrongly requested, silently leaving the panel always-visible. Both
  names are requested now, for compatibility across builds. Its value
  (`"{model_type}|{timestamp}"`) is parsed the same way Wan2GP's own
  `_model_choice_target_model_type` does, and the panel is shown only when
  the model type starts with `minimax_h3_ref2va`. If neither name resolves,
  the panel falls back to always-visible rather than silently disappearing
  -- it still has no effect on any other model either way, this only
  changes whether it's shown.
- Wan2GP auto-saves the whole form continuously as you edit any field (via
  `save_inputs`/`prepare_inputs_dict`), which is also what the real Generate
  button ultimately reads from. So instead of writing into that
  continuously-rebuilt settings dict directly (which the very next field
  edit would silently wipe, since none of the panel's widgets are native
  form fields Wan2GP's own save logic knows about), the panel writes its
  JSON payload into a namespaced key on the session `state` dict this
  plugin owns (`state["_h3refmod_selection"]`) that nothing else in Wan2GP
  ever touches.
- `prepare_inputs_dict` itself is wrapped (via `self.set_global`, Wan2GP's
  own supported way for a plugin to replace one of its globals) so that,
  *every* time it runs -- including the one that matters, right when
  Generate is clicked -- it re-reads that stashed key and folds it into that
  call's `custom_settings`. This survives the autosave cycle by construction,
  since it re-injects on every single call rather than being overwritten by
  one. The wrapper calls the original function unchanged first and only adds
  to its result for MiniMax H3 Ref2VA model types with a non-empty
  selection stashed -- every other model, and MiniMax H3 with nothing
  selected, behave exactly as before.

**The caveat**: this patches a function used by every model in Wan2GP, not
just MiniMax H3 -- a much larger blast radius than this plugin's other
patches, even though the added logic is narrowly scoped and wrapped in its
own `try/except` (a failure here logs a warning and leaves the original
result untouched, it never raises). If you notice *anything* unusual with
non-MiniMax-H3 generations after enabling this plugin, that's the first
place to look, and disabling the plugin removes the patch entirely (nothing
is written to disk). The plugin's own Extract/Library/Generate tab does not
depend on this patch at all and is unaffected either way.

## How the RefMod payload reaches generate() (and the 5-slot trap)

A RefMod selection travels to `pipeline.generate()` inside the task's
`custom_settings` dict, under the key `h3_refmod_state`. Getting it there is
less obvious than it sounds.

Wan2GP rebuilds that dict on its way into the queue.
`collect_custom_settings_from_inputs(model_def, inputs)` walks the model's
*declared* custom settings and keeps only those, and its callers assign the
rebuilt dict straight back over `inputs["custom_settings"]` --
`validate_settings` (and so `process_prompt_and_add_tasks`), `validate_edit`
and `validate_task` all do. An undeclared key is dropped silently: no error
anywhere, and `generate()` just runs an ordinary render.

Up to v0.47.0 this plugin survived that by declaring a setting of its own on
MiniMax H3's model definition. That works only while a slot is free. A model
may declare at most `CUSTOM_SETTINGS_MAX` = 5 (`wgp.py`, and again in
`shared/extra_settings.py`), `get_model_custom_settings` truncates the rest
with `custom_settings[:MAX]`, and the cap exists because Wan2GP's form builds
exactly five sets of components. On Wan2GP 20.21 MiniMax H3 declares its own
mask denoising mode, audio refinement, the two excerpt positions and **Veda
Full Attention Layers** -- five on its own -- and other H3 plugins add more.
This plugin's declaration landed sixth, was cut, and every RefMod selection
was then dropped at submission. v0.47.0 and earlier printed a warning about
this at startup; that warning meant RefMods really were being ignored on the
Media Generator page.

Since v0.48.0 the declaration is not what carries the payload.
`install_custom_settings_passthrough` wraps
`collect_custom_settings_from_inputs` (requested and replaced through
Wan2GP's own `request_global` / `set_wgp_global` plugin API, so the binding
that `validate_settings` resolves is the patched one): the original runs
untouched, and afterwards this plugin's own keys are copied back from the
inputs. Nothing is declared, nothing can be truncated, and no extra text box
appears on Wan2GP's form. A validation error from the original is passed
through unchanged, so a bad value is still rejected and the payload is not
smuggled past a rejection.

The slot is still claimed, but only when one is genuinely spare
(`len(existing) + 1 <= CUSTOM_SETTINGS_MAX`): a second, independent route on
installs that have room, and on a full install it is left to the models and
plugins that need one. "Check setup for this model" in the plugin tab reports
which routes are live.

## How the RefMod injection itself works (for anyone auditing this)

Wan2GP's `MiniMaxH3Pipeline.generate()` builds a `refs` list (kind/shape
metadata) and a `visual_latents` list (the actual VAE latents) from whatever
live references you pass it, via two internal helpers,
`_add_image_reference` and `_add_video_reference`. Those lists are local to
`generate()`, so a plugin outside Wan2GP's own source tree cannot reach into
them directly -- and reimplementing that ~300-line method here would be
fragile and guaranteed to drift out of sync with upstream.

Instead, `patches.py` applies four small, targeted monkeypatches to the
already-imported `MiniMaxH3Pipeline` / `family_handler` classes at plugin
load time:

1. `_add_image_reference` / `_add_video_reference` are wrapped to recognize a
   tiny sentinel object carrying a precomputed latent; when they see one they
   append it straight into `refs` / `visual_latents` (skipping the pixel
   resize + VAE encode a live reference goes through), and otherwise fall
   through to the original, unmodified implementation.
2. `generate()` is wrapped so that, just before calling the original, it
   reads a small JSON blob out of Wan2GP's own generic `custom_settings`
   channel (already plumbed end-to-end from a submitted task to
   `pipeline.generate(**kwargs)` for several other models) and turns it into
   sentinel objects appended to `input_ref_images` / `input_frames` /
   `input_frames2` -- the same public parameters a live reference uses. This
   is what lets a RefMod apply even when you supply *no* live reference at
   all, which is the entire point of the feature.
3. The same wrapper also recognizes a second `custom_settings` key that means
   "this call is a RefMod extraction, not a real render": it runs the VAE
   encode/compression directly and returns `None` immediately, which is
   exactly what `generate()` already does when a user aborts mid-generation
   -- so nothing downstream needs to change to handle it gracefully.
4. `family_handler.query_model_def` is wrapped to add two "text"
   `custom_settings` entries (ids `h3_refmod_state` / `h3_refmod_extract`,
   the two keys used above) to MiniMax H3's model definition. **This one
   isn't optional.** Wan2GP validates every submitted task's
   `custom_settings` against the ids the target model declares (via
   `collect_custom_settings_from_inputs`, called from `validate_settings`
   for *every* task, including ones submitted through the API/plugin path)
   and silently replaces anything else with `None` -- so without this,
   points 2 and 3 above would build a correct payload that then gets wiped
   out one step later, with no error anywhere to explain why generation
   just... ran normally instead of doing what was asked. (This was exactly
   the bug in the first published version of this plugin: extraction quietly
   ran a full render instead of saving a mod, with nothing in the logs
   pointing at the real cause.)
5. Wan2GP builds its entire model catalog (`models_def`, what
   `get_model_def()` reads from -- a plain dict) **once, at import time,
   before any plugin is loaded.** Patching `query_model_def` (point 4) has
   no effect on entries computed before the patch existed -- it only affects
   *future* calls. So `plugin.py`'s `post_ui_setup` (which runs once
   Wan2GP has finished injecting plugin globals, still before the app starts
   serving requests) calls Wan2GP's own `refresh_model_defs()` -- its
   supported way to rebuild that catalog on demand -- once, forcing every
   MiniMax H3 model definition to be recomputed through the now-patched
   function. (This was the second bug found while fixing the first one: the
   `query_model_def` patch alone was necessary but not sufficient, since it
   never got a chance to run before the catalog it was supposed to affect
   had already been built.)
6. `prepare_inputs_dict` is wrapped (also via `post_ui_setup`, using
   `self.set_global`) to make the *inline* Media Generator panel work --
   see "How the inline panel works" above for the full explanation. Its
   patch is scoped as narrowly as possible (only touches its result for
   MiniMax H3 Ref2VA model types with a stashed selection) and wrapped in
   its own `try/except` (any failure leaves the original result untouched).
7. `_as_video` (a plain module-level helper in `pipeline.py`) is wrapped so
   it passes a video-kind RefMod sentinel through unchanged instead of
   crashing on it. `generate()` runs every entry of `input_frames`/
   `input_frames2` through this function itself, *before* looping over them
   to call `_add_video_reference` -- so the sentinel has to survive this
   call too, not just the one inside `_add_video_reference`, or it fails
   with `'_RefModVideoSentinel' object has no attribute 'ndim'` before point
   1's patch ever gets a chance to run.
8. Right after that, `generate()` also computes a total-duration budget
   check (`sum(video.shape[1] for video in video_sources) / fps`, enforcing
   Ref2VA's 15-second reference cap) before ever reaching
   `_add_video_reference`. The video-kind sentinel exposes a `.shape`
   property for exactly this -- a plausible reconstructed pixel-space shape
   derived from the latent's own dimensions (undoing the video VAE's causal
   4:1 temporal compression and 16x spatial downsampling), not real pixel
   data, since a RefMod has none to offer.
9. `validate_generative_settings` (a third staticmethod on the same
   `family_handler` class as point 4, patched alongside it) is wrapped so an
   audio reference doesn't get rejected as "0 visual references" just
   because the visual side is coming entirely from RefMods. This check runs
   *before* `pipeline.generate()` is ever called, straight off the raw
   native form fields (`image_refs`/`video_guide`), with zero visibility
   into RefMods -- so without this, combining an audio reference with
   RefMod-only visuals (no live reference image/video) would always be
   rejected by this pre-flight check, even though the RefMods would have
   supplied enough visual references once actually injected. The patch
   calls the original function first, unchanged, and only steps in for this
   one specific failure message -- recounting visual references with
   RefMods included and clearing the error if that's now enough; every
   other rule the original function enforces (durations, per-type caps,
   control-video-specific checks) is left completely untouched.
10. `_resize_video` (another module-level helper in `pipeline.py`, present
   in newer Wan2GP builds) is wrapped to pass a video-kind sentinel through
   untouched. Newer versions resize each reference video to the output
   resolution right before `_add_video_reference`; a RefMod carries an
   already-VAE-encoded latent rather than pixels, so there is nothing to
   bicubic-resize (and no pixel tensor to `.permute()`) -- the latent goes
   into the packed sequence at its own saved resolution. On older builds
   without this helper the patch is simply skipped.
11. `get_model_settings` (a plain wgp.py function, patched via
   `self.set_global` like `prepare_inputs_dict`) closes a gap that one
   doesn't cover: clicking **Generate** on the Media Generator page doesn't
   call `prepare_inputs_dict` again -- it reads the task straight out of
   `get_model_settings(state, model_type)`, a cache last refreshed whenever
   `save_inputs`/`prepare_inputs_dict` most recently ran, which only
   happens when a *native* form field changes. If the last thing touched
   before clicking Generate was a RefMod picker in the inline panel and
   nothing else, that cache could be one selection behind. This wraps
   `get_model_settings` to re-apply the same freshest-`state[STASH_KEY]`
   injection one more time, right at the point the task is actually
   assembled -- the last possible moment before it's queued.
12. `_load_audio_reference` and `_add_audio_reference` (both bound methods
   on `MiniMaxH3Pipeline`, patched the same way as their image/video
   counterparts) let an audio-kind RefMod's sentinel pass through and skip
   re-encoding, exactly mirroring points 2 and 3 above -- `generate()` calls
   `_load_audio_reference(audio_guide)` inline, *before* `_add_audio_reference`
   ever sees it, so the loader needs the same "pass a sentinel through
   untouched" treatment `_as_video` gets for video.
12b. `_prepare_audio_references` (present in newer Wan2GP builds; patched
   only if found) closes a gap the point above doesn't: some builds route
   every audio reference through this function first, which computes a
   *shared* 15-second duration budget across all audio sources up front
   (checking `torch.is_tensor(source)` vs. `sf.info(source).duration`,
   which crashes on a plain sentinel object -- neither a real waveform nor
   a file path) and can truncate whichever "waveform" it produces per
   source if the combined total goes over. A `torch.Tensor` subclass isn't
   a safe fix here either: the function's own truncation slicing on a real
   waveform isn't guaranteed to preserve a custom subclass or a `.latent`
   attribute across the op, which would silently detach the real data from
   the result. The patch instead mirrors the original function's exact
   duration/truncation logic, with a dedicated `isinstance`-checked branch
   for RefMod sentinels that computes duration from (and, if needed,
   truncates) the real `.latent` tensor's own time axis directly, then
   re-wraps the result back into a sentinel so `_add_audio_reference`
   downstream still recognizes it. Every non-sentinel source is delegated
   to the untouched original per-source logic, unchanged.
13. **Sliding windows.** WanGP calls `generate()` once per window and passes
   `custom_settings` (carrying the RefMod selection) every time, so a mod is
   in principle available to every window. What its own live references do,
   checked in `wgp.py`: `src_ref_images` and `audio_guide` are both assigned
   *before* the window loop and handed to every `generate()` call, and a
   reference video (`-`) is re-extracted from frame 0 on every window
   (`guide_frames_extract_start = 0 if reference_videos`). The `window_no ==
   1` gates nearby only skip *re-preprocessing* them; they do not stop them
   being passed. So **image and audio mods are injected on every window**,
   matching that exactly -- which is what keeps an identity stable instead of
   drifting into a different face a window or two in.

   Video mods are the one case with a real trade-off, and the inline panel
   exposes it as **"Video mods on sliding windows 2, 3, ..."**:

   - **First frame as a still** (default) -- the mod's first latent frame
     goes in as an image reference, labelled `<Picture N>`. Keeps the
     identity; cannot reproduce the clip's motion, so none of its frames can
     surface at the window boundary.
   - **Whole clip, like a live reference video** -- full parity with a live
     reference video. Strongest conditioning, but a few of the mod's own
     frames can show up at the boundary.
   - **Not at all** -- the mod applies to the first window only (what
     v0.30-v0.35 did for every mod kind).

   A plain single-window generation never sets `window_no` above 1, so none
   of this affects it.

14. `_prepare_condition_rows` is wrapped to lift Wan2GP's own reference
   caps for RefMods. `generate()` enforces "at most 12 references: 9
   images, 2 videos, 2 audio clips" *inline*, between building the
   reference list and using it -- a UI/product limit, not an architectural
   one (MiniMax H3 uses runtime-computed RoPE positions, an unbounded
   reference loop, and free-running `<Picture N>` labels; the ComfyUI
   community has verified 15 image references working). RefMod latents are
   always appended immediately, in natural order. Only the `refs` entries
   of RefMods that would push the check over its limits are held back from
   it, then reinserted **at their original positions** from
   `_prepare_condition_rows`, which runs right after the check. Keeping
   natural order matters: the latent-upscaler refinement pass (phase 2)
   re-adds references into fresh lists and aligns them with phase 1's by
   position. As many RefMods as fit stay visible to the check, so the
   separate "at least as many visual as audio references" rule still holds
   when a live audio clip relies on RefMod visuals. Video/audio RefMods
   beyond Wan2GP's two native kwargs each are added directly, in both
   phases. Live (non-RefMod) references are still counted normally.

15. Newer Wan2GP builds expose a **third** native reference-video slot
   (`input_frames3`, flag `*`) and a third audio one (`audio_guide3`, flag
   `D`), and raised their own caps to 9 images / 3 videos / 3 audio. The
   plugin detects which of these kwargs `generate()` actually accepts and
   fills them before falling back to direct injection, so it works on
   builds with either two or three native slots.
16. Those builds also share a 15-second budget between reference videos by
   trimming them (`video[:, :max_frames]`, when `-` is in
   `video_prompt_type` -- a flag older settings get migrated to
   automatically). A RefMod carries a latent, not pixels, so the video
   sentinel implements that one slicing form: the pixel-frame count is
   converted back to latent frames (undoing the causal 4:1 temporal
   compression) and a trimmed sentinel is returned. Without it, two or more
   long video RefMods raise "'_RefModVideoSentinel' object is not
   subscriptable".

17. The plugin declares **one** custom setting (`h3_refmod_state`), not two.
   Wan2GP keeps only the first `CUSTOM_SETTINGS_MAX` (5) custom settings a
   model declares -- `get_model_custom_settings` truncates with
   `custom_settings[:MAX]` -- and MiniMax H3 Ref2VA now declares four of its
   own (Mask Denoising Mode, Audio Refinement, and the two excerpt-position
   settings). A second slot would be the sixth and get dropped silently,
   which is what made RefMod *extraction* run as an ordinary generation.
   Extraction jobs therefore travel inside that same slot, wrapped under an
   `__h3refmod_extract__` key; the old two-slot form is still read so tasks
   queued by an earlier version keep working. If a future Wan2GP build
   declares enough settings to squeeze the slot out anyway, the plugin says
   so loudly in the console instead of failing silently.

18. `_add_image_reference` also tolerates a **video**-kind RefMod being
   handed to it, and `_add_video_reference` an image-kind one. This plugin
   never routes them that way, but another plugin can: MiniMax H3 Image
   Mode folds reference videos into reference images for single-frame
   (text-to-image) output, where a moving reference has no meaning. The
   native image path would then crash in `_to_pil`
   ("int() argument must be ... not '_RefModVideoSentinel'"), so the clip's
   first frame is used as a still reference instead (logged once), and a
   still on the video path is treated as the one-frame clip it already is.

19. **RefMods now reach the prompt.** A reference that arrives natively
   travels two paths: its VAE latent conditions the DiT, *and* its pixels go
   through Qwen3-VL to be embedded in the text stream at a `<Picture N>: ` /
   `<Video N>: ` label (`<Audio N>: ` is text-only). A mod file holds only a
   latent, so mods used to get no label -- and H3's own prompt structure
   (`subject_definitions: <Subject 1> is the violinist from <Picture 1>`)
   had nothing to bind to, which is why a mod's effect could be weaker than
   the same reference supplied live. Extraction now stores a few frames
   beside the latent as JPEGs (`enc_0..enc_N`, plus `enc_times` /
   `enc_layout` / `enc_fps` metadata -- the same layout
   ComfyUI-Fantastic-MiniMaxH3-PromptBuilder and the Refmod fork use, so
   mods stay interchangeable), and each reference contributes its own
   presentation entry at generation time. **Numbering follows the picker
   rows, one label per image**: a two-image mod in Image Mod 1 becomes
   `<Picture 1>` and `<Picture 2>`, a one-image mod in Image Mod 2 becomes
   `<Picture 3>`. Live references from the main form are added first and
   take the lower numbers. Frames are dimmed toward mid-grey in step with
   a mod's Strength, so the encoder is never shown a stronger reference
   than the DiT gets. Mods extracted before this still work -- they simply
   get no label until re-extracted. Costs: the vision encoder adds tokens
   per labelled image/video mod, and mod files grow by roughly 10-30 KB per
   stored frame (audio mods pay neither -- their label carries no pixels).

20. **Mods are fitted to the canvas each phase renders at.** Two-phase
   generation renders phase 1 at half resolution (`H3_TWO_PHASE_SCALE`), and
   every live reference is fitted to that smaller canvas before being
   encoded -- `_prepare_image_reference` resizes to a pixel budget of
   `target_w * target_h * relative_size / 100`, reference videos go through
   `_resize_video`. A RefMod arrives already encoded, so nothing used to fit
   it, and phase 1 received a reference several times larger than the frame
   it was conditioning. The latent is now resampled on its spatial axes only
   (time and the 24 channels untouched), aspect ratio kept, both axes kept
   even for the DiT's 2x2 patching, and **only ever made smaller** -- a mod
   extracted below the canvas is left exactly as it is rather than blown up
   into detail it never had. The fit is gated on the canvas actually being
   reduced (compared against the full `width`/`height` this generate() call
   was given), so **single-phase runs and phase 2 are untouched**.

21. **Image / single-frame output handles video mods itself.** Recent WanGP
   builds fold reference videos into the image references natively when the
   output is a single frame: `input_ref_images = [..., guide_to_float(
   input_frames)]`, then `video_references = False`. Two consequences for
   RefMods: `guide_to_float()` reads `.dtype` (every sentinel now reports its
   latent's, so the helper returns it untouched instead of raising
   `AttributeError`), and only the *first* reference video survives that
   fold. So on image output the plugin converts **every** video-kind mod to a
   still reference itself -- first latent frame each -- before the native
   slots are ever filled, and relabels its prompt entry `<Picture N>` rather
   than `<Video N>`, matching the single still the DiT actually receives.

## Two-phase: how a mod reaches phase 1

Phase 1 of a two-phase run renders at half resolution, and point 20 below
fits mods to that smaller canvas. Two settings in the panel control *how*,
both ported from the [Refmod-Fork](https://github.com/jedsdead/Refmod-Fork)
and both inert on a single-phase run and in phase 2, which get the full
canvas.

**Shrink method** (default: Re-encode). Only used when something shrinks a
mod -- which, with *Mods in phase 1* left on its default, no longer happens on
an ordinary two-phase run. The original fit averaged VAE latent
cells (`F.interpolate(..., mode="area")`). That is not the same operation as
shrinking the picture: averaging latent cells blurs fine detail, and a face is
the first thing to go. Re-encode instead decodes the mod, resizes the
**pixels** with the pipeline's own `_resize_video`, and encodes again with the
generation's VAE. Both land on exactly the same latent size -- the arithmetic
is shared (`_fit_target_cells`) -- only the resampling differs. It costs one
VAE round trip per mod and target size, cached (16 entries), and falls back to
the resample if anything goes wrong, so a pipeline that cannot decode still
produces a fitted reference instead of failing. Picture mods are rebuilt one
latent frame at a time: a stack of stills was encoded as separate pictures,
and decoding it as a clip would smear them together.

**Mods in phase 1** (default: Full size). The mod is left at its extracted
size in phase 1 rather than fitted to the half canvas. Phase 1 is where a
two-phase run settles identity -- phase 2 restarts from
`H3_PHASE_2_NOISE_LEVEL_START` (0.9035) and only refines -- so a mod that
arrives there soft has little left to give.

It does cost several times the reference tokens: measured on a 90x160 mod,
405 fitted against 3600 full at a 1280x1280 output (**9x**), and 16x for a
2560x1440 mod at 1280x720. Those multiples sound worse than they are. The
reference is a small part of a packed sequence whose target video alone runs
to tens of thousands of rows, and in practice the extra does not show up as a
measurable slowdown -- which is why this is the default rather than the
cautious option. *Fit to phase 1's canvas* is there for when it does show up,
and then *Shrink method* decides how.

## The pipeline is never held after a generation

Nothing in this plugin may outlive the generation it belongs to. A module-level
reference to the H3 pipeline keeps the whole model graph alive -- transformer,
text encoder, both VAEs, the vision encoder, the latent upscaler -- so when
WanGP releases the model, MMGP cannot give back its pinned RAM (around 20 GiB
for a pruned H3 transformer). Loading the next model then runs into the
reserved-RAM ceiling and fails with a CUDA out-of-memory that looks like it
came from somewhere else entirely.

That is exactly what `_ACTIVE["pipeline"]` did between v0.34.0 and v0.39.1. It
exists because `_resize_video` is a module-level helper with no `self`, so the
video path needs some way to reach the current call's bookkeeping. It is now:

- a **weak** reference, so it can never keep a model alive even if a path ever
  skipped the cleanup;
- **restored to its previous value** in a `finally` around `generate()`, rather
  than simply cleared, because generate() can nest and an inner call must not
  leave the outer one without its pipeline.

The per-call state on the pipeline (`_h3refmod_gen_state`) is dropped in the
same `finally`. It never held the pipeline -- it lives *on* it -- but it does
hold RefMod latents, and those have no reason to survive the generation either.

`bench/leak.py` is the regression test: it runs a generation, drops every
reference the way WanGP does when releasing a model, and asserts the pipeline
is collected, for Ref2VA and FL2VA, single-phase and two-phase.

## Which model extracts a mod

The Extract tab's model picker lists every MiniMax H3 model that can encode a
reference: Ref2VA and its pruned variant, MiniMax-H3-Image and its pruned
variant, and P-H3-Image.

The choice matters less than it looks. All of these share one VAE **encoder** --
the image checkpoints re-tune the decoder and `post_quant_conv` and leave the
encoder frozen -- so the same source gives the same mod whichever one does the
encoding, and a mod extracted on any of them works on all of them. Pick
whichever model you already have loaded and skip a model swap.

The one real difference is **audio**: the image models are built with
`audio_vae=None`, so they cannot encode an audio mod at all. Selecting an
image model together with a reference audio file now says so straight away,
and extraction refuses it with a message rather than failing mid-run. Extract
audio mods on a Ref2VA model; the result is usable wherever audio is.

## MiniMax-H3-Image

MiniMax's own image model on the H3 architecture: 6 fixed steps, no audio
stream, a 2D ViT decoder, up to 16 reference images. Architectures
`minimax_h3_image` and `minimax_h3_image_pruned`, added in WanGP v19.29, which
in the same release renamed P-H3-Image's architecture to `minimax_p_h3_image`.

Mods work on it and it needs no new route: like P-H3-Image it is built with
`reference_mode=True`, so it takes the ordinary Ref2VA path.

**The latents are the same.** This is what makes a mod extracted on Ref2VA or
FL2VA usable here, and it holds for two independent reasons. In WanGP's code,
`MiniMaxH3VideoVAE` passes the same `LATENTS_MEAN` / `LATENTS_STD` whatever
decoder it is given, and the `IMAGE_DECODER` preset sets only `decoder_*`
keys -- the encoder is untouched. And in the released weights, MiniMax froze
the H3 encoder and fine-tuned only the decoder and `post_quant_conv`, on H3's
24-channel latent format. So the mod is not merely in a compatible space: it
is produced by the same encoder.

The same three differences as P-H3-Image apply and are already handled: no
audio VAE (audio mods skipped with a message, audio extraction refused up
front), a still output (video mods become single stills labelled
`<Picture N>`), and no second phase (`guidance_max_phases` locked to 1).

One difference of its own: H3-Image sizes its live references itself -- kept as
supplied when the short edge is within 1024-2048, otherwise scaled, then
cropped to whole 32px patches -- and shows the text encoder a 1024px short
edge. Mods bypass that sizing, because they arrive already encoded; the packer
takes each reference at its own latent size, so this costs nothing. It does
mean the plugin's own prompt-view resolution is what the text encoder sees of
a mod, and its 1024px default happens to match what H3-Image gives a live
reference.

`H3REFMOD_H3_IMAGE=0` turns mods off for this model alone, independently of
`H3REFMOD_P_H3_IMAGE`.

## P-H3-Image

"P-H3-Image 8-Step 20B" (Pruna AI) makes a single still image, or edits one
with up to 8 input images, on MiniMax H3's FL2VA transformer with a
Qwen3-VL-4B text encoder and a single-frame VAE decoder. Mods work on it, and
it needs no new route: despite having no video at all, it is built with
`reference_mode=True`, so it takes the ordinary Ref2VA path.

Its VAE is a different checkpoint, but the same `MiniMaxH3VideoVAE` class with
the same `LATENTS_MEAN` / `LATENTS_STD`. `single_frame` only sets
`decoder_patch_size_t`, which the **encoder** never sees, so a mod extracted on
a video H3 model is in the same latent space as one extracted here, and the two
are interchangeable.

Three things are different and are handled:

- **No audio VAE.** The model is built with `audio_vae=None`, so
  `_encode_audio` would raise an `AttributeError` mid-generation. Audio mods
  selected on this model are skipped with a message, and the visual ones go in
  as usual; an audio-only selection leaves the generation completely untouched.
  Extracting an audio mod here is refused up front, with a message naming
  the reason. The check asks the pipeline for its `audio_vae`, not the model
  name, so a finetune under any name behaves correctly.
- **A still output.** Video mods become single still references, the same
  conversion already used for text-to-image, labelled `<Picture N>` rather than
  `<Video N>`. WanGP forces `image_mode` to 1 for any model declaring
  `image_outputs`, but the pipeline's own `image_model` flag is checked too.
- **No second phase.** Its definition locks `guidance_max_phases` to 1, so the
  phase-1 fitting options never apply here, whatever they are set to.

`H3REFMOD_P_H3_IMAGE=0` turns mods off for this model alone.

WanGP v19.29 moved P-H3-Image to the architecture `minimax_p_h3_image` and gave
`minimax_h3_image` / `minimax_h3_image_pruned` to MiniMax's own **H3-Image**
model. Since v0.43.1 the plugin follows the rename (the old name is still used on a
WanGP without H3-Image); RefMods are not offered on H3-Image itself, which sizes
and labels its references its own way and has not been tested with mods.

## FL2VA and FL2VA ControlNet

RefMods work on FL2VA, its finetunes (VDN and others) and the FL2VA
ControlNet-Union model, not only on Ref2VA. The route is necessarily
different, because FL2VA has no reference inputs at all: its pipeline is
built with `reference_mode=False`, and anything left in `input_ref_images` or
`input_frames` raises *"Image, video, and audio references require the Ref2VA
checkpoint"*.

The transformer, though, is model-agnostic. `MiniMaxH3Model._layout` picks
`build_ref2va_packed_sequence` purely on `payload["refs"]` being non-empty,
and that packer already accepts first/last-frame keyframe anchors alongside
references -- so FL2VA's own start and end frames survive untouched. The
ComfyUI original relies on exactly this: its Apply node appends ref blocks to
whatever conditioning it is handed, FL2VA included.

So on FL2VA the mods bypass `generate()`'s reference inputs entirely:

- their latents are appended to the condition latents inside
  `_prepare_condition_rows` (phase 1, plain phase 2, and tiled phase 2, which
  appends reference rows whole to every tile);
- `payload["refs"]` is filled at the top of the transformer's `forward`,
  but only when `generate()` left it empty -- phase 1 builds it as `None` and
  both phase-2 paths reset it to `None`, while a Ref2VA run fills it itself
  and is never touched;
- prompt labels are appended to the presentation *after* FL2VA's own
  keyframes, so a start frame keeps `<Picture 1>` and the mods follow it.

**ControlNet** needs one more thing. Its control rows carry one blank row per
condition row ahead of the video, and that block is built from
`condition_latents` *before* the mods are appended, so `_prepare_control_rows`
is patched to count them too. Without it the two row counts diverge and
`_control_stream` raises *"control rows must match the packed video rows"*.

Two-phase runs are handled up front rather than per reference: FL2VA cannot
size a mod inside `generate()` the way the Ref2VA hooks do, so each pass gets
its own copy, phase 1's fitted to the half-size canvas.

Staged mods are cleared in a `finally` around `generate()`, so nothing can
leak into the next generation. Each half can be turned off without editing code, which is the first thing to
try if an FL2VA render misbehaves:

```
set H3REFMOD_FL2VA=0        # mods only on Ref2VA, exactly as before v0.39
set H3REFMOD_CONTROLNET=0   # FL2VA yes, the ControlNet model no
```

The first time each pass reaches the transformer, the plugin prints a
`[H3RefMod] FL2VA check | ...` row report: the condition rows it fed against
what the packer expects, derived the same way the real packer and the real row
assembly derive them. If any line says MISMATCH, that is a concrete bug and
those lines identify it.

This ports the FL2VA support from the
[Refmod-Fork](https://github.com/jedsdead/Refmod-Fork) by jedsdead; the fork's
other additions (per-mod size limits, phase-2 options, the Decompile tab,
voice mods) are not included here.

## Strength and Influence: two different dials

Each visual mod row has two sliders, and they act on completely different
things. They are independent: you can set either without touching the other.

**Strength (0 to 2, default 1)** changes *what the reference contains*. It
blends the stored latent toward a blurred copy of itself
(`core.weighted_latent` / `_blur_latent`, factor 8 spatially). Below 1 the
reference keeps its layout and colour but loses fine detail, so the model has
less to copy -- useful when a mod is dragging texture, grain or a hairline
across into the output. Above 1 it extrapolates past the original encode,
sharpening beyond what was saved. What Strength does *not* do is tell the
model to care less: a blurred reference is still a reference at full
authority, and the model will faithfully reproduce the blur.

**Influence (0 to 100, default 100)** changes *how much authority the
reference carries*, and it is the one that behaves like a LoRA weight. It is
not something this plugin invented: MiniMax H3 packs a reference into the same
sequence as the target and gives every row a declared timestep, which is the
model's trained "how much do I trust this row" channel. Condition rows
normally take `VISUAL_COND_TIMESTEP` (0.999) -- essentially "this is clean,
believe it". Influence lowers that for one reference: its rows are built as
`timestep * latent + (1 - timestep) * noise`, and the DiT is told that same
timestep, so attention discounts the row the way it was trained to discount a
noisy one. At 100 nothing is changed at all and the model's default applies,
exactly as before this dial existed.

The dial is not the timestep itself, and the reason is worth knowing. What
reaches attention scales with the signal-to-noise ratio of the row,
`t / (1 - t)`, which is wildly non-linear near the top:

| timestep t | signal:noise | cosine similarity to the clean row |
|---|---|---|
| 0.95 | 19.0 | 0.999 |
| 0.90 | 9.0 | 0.994 |
| 0.80 | 4.0 | 0.970 |
| 0.70 | 2.3 | 0.919 |
| 0.60 | 1.5 | 0.832 |
| 0.50 | 1.0 | 0.707 |
| 0.40 | 0.67 | 0.555 |
| 0.30 | 0.43 | 0.394 |

Anything above t = 0.8 is still a clean reference, and below t = 0.3 the row
is noise and the reference is gone either way. Everything perceptible happens
as the ratio crosses 1, around t = 0.5 -- which is also exactly where a
flow-matching schedule puts sigma = 0.5, the point where structure is settled
but detail is not. So the dial maps 0..99 linearly onto **t = 0.30 to 0.795**,
0.005 per notch, and 100 means off:

| dial | 100 | 99 | 80 | 60 | 50 | 40 | 20 | 0 |
|---|---|---|---|---|---|---|---|---|
| timestep | *off* | 0.795 | 0.70 | 0.60 | 0.55 | 0.50 | 0.40 | 0.30 |

Up to v0.46.x the slider *was* the timestep, over 0.05 to 1.0. That spent 42%
of its travel between 1.0 and 0.6, where almost nothing changes, and another
26% below 0.3, where the reference is already gone. The dial now spends about
40% of its travel on t = 0.6 to 0.4. `INFLUENCE_T_FLOOR` and
`INFLUENCE_T_CEILING` in `patches.py` are the two constants to move if you
want a different band. A selection saved by v0.46.x carries the old
`influence` key and is still read on the old raw-timestep scale, so it keeps
behaving as it did; the dial writes `influence_pct`.

WanGP already does this for its own `input_video_strength`, which maps a user
slider straight onto a condition timestep
(`soft_anchor_timestep` in `pipeline.py`); this applies the same idea per
reference, which WanGP never wired up.

Both halves of an Influence below 100 always happen together, or neither does.
Noising a row while telling the model it is clean does not give a weaker
reference, it gives a corrupted one -- so `_condition_influence` builds the
rows and records their spans in a single walk over the same latent list,
counting rows from each latent's own shape. If anything about the line-up
cannot be confirmed (remake mode renumbers the condition rows; a visual-latent
count that doesn't match keyframes + references), it logs that and leaves every
reference at the model's default. Strength is never affected by that
fallback.

Rough guide, though it is worth testing on your own mods: 100 for an identity
you want held exactly; 60 to 40 is where the reference visibly starts losing
arguments to the prompt and the scene; below ~20 it is a hint. Reports from
testing put the clearest step between dial 60 and 40.

Audio rows have no Influence slider. An audio condition row lives in
`layout.audio_indices` and takes `AUDIO_COND_TIMESTEP`, while the row spans
`build_row_timesteps` accepts index `layout.video_indices` -- there is no
trained channel to carry it, so rather than offer a dial that does nothing the
slider is hidden and the value dropped. Audio rows keep their Strength dial,
which works as it always did.

## The two channels a RefMod feeds, and what each one's resolution control does

A mod conditions the model through **two separate circuits**, and each has its
own resolution control in Advanced.

**Ref resolution (short edge)** -> the VAE latent -> the DiT. This is a *cap,
never an upscale* (`resize_cthw` does `min(1.0, cap / short_edge)`): a source
whose short edge already sits below it is encoded untouched. A 2560x1440
photo with the cap at 2048 is encoded at 2560x1440, and raising the cap to
4096 would change nothing. Aspect ratio is preserved, so only the short edge
is compared: an 8000x2048 panorama passes through whole, at 500x128 latent
cells (16000 tokens, a 3 MB latent).

**Prompt-view resolution (long edge)** -> JPEG frames -> Qwen3-VL. This is the
channel that binds the mod to its `<Picture N>` label, which is how the prompt
can say "the woman from `<Picture 1>`". A *live* reference is shown the whole
image at the generation canvas; mods used to be capped at 512 px, which is a
6x deficit in vision tokens on the circuit that carries recognition:

| stored long edge | JPEG size | vision tokens |
|---|---|---|
| 512 (old default) | 83 KB | 144 |
| **1024 (new default)** | **237 KB** | **576** |
| 1536 | 440 KB | 1296 |
| 2048 | 687 KB | 2304 |
| *live reference, 1280x720 canvas* | - | *880* |
| *live reference, 1344x768 canvas* | - | *1008* |

Qwen3-VL's own ceiling for a still is 16.7 Mpixels, far above anything offered
here, so this slider is purely a cost dial: a few hundred KB of mod file and a
few hundred tokens through the text encoder, paid once per generation. Video
mods keep a lower per-frame cap (`ENC_MAX_EDGE_CLIP`), since a clip stores up
to 8 views. JPEG is written at quality 96 with `subsampling=0`, because the
default 4:2:0 halves color detail and that is where skin tone and eye color
live.

Existing mods are unaffected and keep working; they carry whatever prompt-view
they were extracted with. Re-extract to benefit.

VAE tiling is now enabled before extraction encodes anything. Extraction runs
before the pipeline's own `_configure_tiling()`, so on the first task after a
model load the VAE was still untiled and a large source could exhaust VRAM in
a single encode.

## Mode, Pool grid and Identity refinement: what actually applies

`Mode` decides which of the two extraction branches runs, and three Advanced
controls only exist on one of them:

| Control | `training` | `encode` |
|---|---|---|
| Ref resolution | used | used |
| Pool grid H / W | used | **ignored** |
| Identity refinement steps | used | **ignored** |

In `encode` the latent is kept exactly as the VAE produced it: there is no
pooled grid to size, and nothing to refine *towards*, because the full encode
is already the target the refinement would aim at. The saved metadata shows
it (`"pool": "full-res ...", "optimize_steps": 0`), and two `encode` mods that
differ only in those settings come out byte-for-byte identical. The extract
form now hides both controls when Mode is `encode` and says so, instead of
leaving them there to be set to no effect.

Measured on a real 1440p portrait (full-res latent 90x160, 3600 tokens),
relative error of the mod's reconstruction against that full latent:

| Setting | Grid | Tokens | Rel. error |
|---|---|---|---|
| training, pool 16, 0 steps | 8x16 | 32 | 0.551 |
| training, pool 16, 500 steps | 8x16 | 32 | 0.525 |
| training, pool 64, 0 steps | 36x64 | 576 | 0.358 |
| training, pool 64, 500 steps | 36x64 | 576 | 0.319 |
| encode | 90x160 | 3600 | 0.000 |

So Pool grid is the parameter that matters in training mode (it sets both the
detail kept and the token cost), refinement buys roughly another 5-11% on top
of whatever grid was chosen, and `encode` makes both irrelevant by keeping
everything. Note the grid is adjusted to the source's aspect ratio, so "64" on
a 16:9 source becomes 36x64, not 64x64.

Refinement converges: error stops moving at about 200 steps (0.3190 at 200,
0.3190 at 2000), so values above a few hundred cost time and change nothing.

None of this edits any file inside your Wan2GP install; it's applied purely
in-memory, once, and is safe to apply twice (idempotent) if the plugin is
reloaded.

## Known limitations / not (yet) ported

Compared to the ComfyUI pack, this version does **not** include:

- The A/B "axis" loader (two mods on one signed slider).
- Bulk folder extraction.
- Saved/shareable curve-graph PNG presets.
- The per-denoising-step curve wrapper (`H3 RefMod Step Curve`) -- only the
  per-frame curve (baked in once, at injection time) is available here.
- More than 2 simultaneous **video-kind** mods in one generation, at most 2
  **audio-kind** mods, and at most 9 **image-kind** mods (12 total) -- these
  are Wan2GP's own native Ref2VA reference limits, not an extra restriction
  added by this plugin. Video and audio each have their **own**, separate
  15-second budget -- they don't share one.
  **A mod extracted from several stacked images counts once per image it
  contains**, not once per mod: a mod trained on 5 images uses 5 of the 9
  available image slots by itself. This isn't a soft cap this plugin could
  safely raise -- MiniMax H3's own packing code assigns a single-frame
  position grid to every "image" reference, so feeding it more than one
  frame either crashes or leaves every frame at the exact same position
  (silently indistinguishable to the model), rather than degrading
  gracefully. A live counter above the mod pickers (**Images: X / 9**,
  **Video: ~Xs / 15s**, **Audio: Xs / 15s**) tracks this in real time,
  accounting for strength, copies, and each selected mod's own frame count,
  so you don't have to do the math by hand or discover an overflow only
  when generation fails.
- The inline panel (and this plugin's own Generate tab) offer 9 image-kind +
  2 video-kind + 2 audio-kind mod slots -- matching MiniMax H3 Ref2VA's own
  native caps on each, so there's no situation where a slot is available but
  couldn't possibly be used.
- The inline panel hides automatically after a model switch (see "How the
  inline panel works" below), but stays visible right after Wan2GP starts
  if a MiniMax H3 Ref2VA model was already selected and nothing else has
  been switched yet -- there's no confirmed signal for "the page just
  loaded with model X" to react to, only for an actual switch.

Each selected video-kind mod goes into its own native "Reference/Control
Video" slot -- the exact same mechanism MiniMax H3 Ref2VA's own "Use Two
Reference Videos" option uses, one mod per slot -- rather than being merged
into a single combined tensor. Since there are only 2 such slots, at most 2
video-kind mods can be used per generation (matching the 2 "Video Mod" rows
in the picker); if a live reference video from the main form already
occupies both slots, video-kind mods have nowhere left to go and generation
falls back to running without them (logged, not a hard failure). The two
slots are fully independent -- mods of different resolutions can be used
together without issue.

## Using a saved RefMod

Each of the up to 9 image + 2 video slots in the picker is a mod name plus
two sliders: **Strength** (0 to 2, default 1), which changes how much detail
the reference still holds, and **Influence** (0 to 100, default 100), which
changes how much authority it carries -- see "Strength and Influence: two
different dials" above. That's the whole surface:
retention, curve, scramble-seed, and per-mod copies were part of earlier
versions of this plugin and have since been removed -- in testing they
added UI complexity without changing outcomes enough to be worth it for
most people, and a strength of 1 already means "use the mod as saved".
Strength above 1 doesn't clip at the mod's original encode -- it extrapolates
past it, which can push a subtle mod harder but can also push it into
artifacts; there's no ceiling built in beyond the slider's own 2.0 max, so
treat values past 1 as an experiment, not a default.

## Testing notes (please read before relying on this)

This plugin was written and unit-tested against Wan2GP's source code
directly, including a fully mocked stand-in for `MiniMaxH3Pipeline` that
exercises the exact extraction and injection code paths above end-to-end.
**It has not been run against the real ~33B/20B MiniMax H3 weights on a GPU**,
since that isn't possible in the environment this was written in. Please
verify, on your own machine, before relying on it:

- That extraction actually produces a plausible reference in a follow-up
  generation (compare a `strength=1.0`, `mode=encode` mod against feeding the
  same image as a live reference -- they should look close to identical).
- That mixing several mods, and the `retention`/curve controls, behave the
  way the tooltips describe.
- What **Influence** actually looks like on your own mods. Its row
  arithmetic is checked against WanGP's real `packing.py`
  (`build_ref2va_packed_sequence` and `build_row_timesteps`), so a
  reference's timestep is known to land on exactly its own rows and nowhere
  else, and the rows are known to be built at the value the DiT is told. What
  no test here can tell you is how a given model *responds* to a discounted
  reference -- whether 0.7 reads as "a bit looser" or as "nearly gone"
  depends on the checkpoint. Start at 1.0, then step down.
- The console/log output during extraction and generation, if anything looks
  off -- every step in `patches.py` prints a `[H3RefMod] ...` line.

If `models.minimax_h3.pipeline` has moved or changed shape in your installed
Wan2GP version, `install_patches()` fails safe: it prints a clear message and
the plugin's tab still opens (with extraction/generation disabled) instead of
crashing Wan2GP's startup.

You may see the `[H3RefMod]` setup lines (patched pipeline, refreshed model
catalog, hooked `prepare_inputs_dict`) printed twice at startup -- Wan2GP
appears to call plugins' `post_ui_setup` more than once during its own
startup sequence. This is harmless (every patch here checks a marker before
re-applying itself) and only costs a fraction of a second rebuilding the
model catalog an extra time; it doesn't indicate anything went wrong.

## License / attribution

This plugin's `core.py` is a close port of `core.py` from
[ComfyUI-MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod)
by Luisa (luisacaotica), MIT License, (c) 2026. The rest of this plugin
(`storage.py`, `patches.py`, `plugin.py`) is new code written for Wan2GP.
