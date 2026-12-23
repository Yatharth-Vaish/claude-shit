# plan.json

The whole edit in one file. Change it, then `./ave look`, `./ave cues`, `./ave render --draft`.

## Anchors

Pin events to *words*, so they survive any re-cut. Accepted everywhere a time is:

| Anchor | Means |
|---|---|
| `"A12"` / `"A12.end"` | when word 12 of source A starts / ends (IDs are in `transcript.md`) |
| `"s3"` / `"s3.end"` | start / end of segment s3 |
| `4.5`, `"start"`, `"end"` | output time in seconds |
| `"A12-0.25"`, `"s3+0.1"` | any of them with an offset |
| `"until": "+1.5"` | 1.5 s after `at` |

If a word gets cut, anything pinned to it is skipped with a warning. Never ignore the warning.

## Fields

**segments**: the cut, in order. Reorder the list to restructure the video.
`id` (s1, s2...), `src`, `in`, `out` (source seconds), `framing` (1.0 wide, 1.14 tight), `speed`, `gain_db`, `mute`, `focus` ([x, y] 0-1, overrides the face), `fit` (`cover` crops, `blur` shows the full frame over a blurred copy), `transition` (how this segment *enters*), `transition_sec`, `role`, `text` (a note only).
Transitions: `cut whip zoom flash dip fade push_up push_down push_left push_right`.
Take `in` and `out` from the word times in `analysis-A.json`, with about 0.05 s before and 0.09 s after.

**camera**: `{"move": "punch|push|pull|shake", "at", "until", "scale", "amount"}`

**captions**: `style` (`pop clean serif none`), `max_words`, `y`, `size`, `color`, `accent`, `upper`, `highlight` (word IDs), `hide` ([[from, to], ...] for when a graphic says it instead)

**text**: `{"at", "until", "text", "sub", "style": "title|stat|label|lower|serif", "enter", "exit", "x", "y", "size", "color", "accent", "bg"}`. A `stat` counts up to its number by itself.

**overlays**: `{"at", "until", "file", "mode": "full|card|pip|alpha", "enter", "exit", "motion": "in|out|left|right|none", "x", "y", "width", "offset", "speed", "audio_db"}`. `alpha` is for transparent motion graphics. Overlay sound is off unless `audio_db` is set.
Entrances for text and overlays: `cut fade pop slide_up slide_down slide_left slide_right rise drop`.

**sfx**: `{"at", "sound", "gain_db", "why"}`. `sound` is a category (`whoosh`, rotates files), a name (`whoosh-heavy`) or a path. The sound's *peak* lands on `at`. `gain_db` is relative to the voice: -5 is big, -13 is a touch, -18 is felt.

**music**: `{"file", "at", "until", "offset", "gain_db", "duck_db", "fade_in", "fade_out"}`. `gain_db` is relative to the voice, and `duck_db` is the further dip while he talks. Several entries make a score.

**drops**: `{"from", "to", "why"}`. Music goes silent, then returns on a beat.

**audio**: `voice` (clean-up chain on or off), `denoise`, `target_lufs`
**grade**: `preset` (`none clean warm cool punch mono`), `strength`, `grain`, `vignette`

`plan.auto.json` is the untouched first draft. The difference between the two is your judgement, on record.
