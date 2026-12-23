---
name: learn-style
description: Learn an editing style by measuring reference videos. Use when the user shares video links or files they admire, says "I like how X edits", asks what makes a video work, or wants a style built from creators they follow.
---

# Learn a style

He knows what he likes when he sees it. Do not ask him to describe it. Measure it.

## 1. Sort into lanes
A lane is one kind of video: `talking`, `cinematic`, `walkthrough`. Averaging a hype edit with a slow film gives mush, so never mix lanes. If it is unclear, look first and then decide.

## 2. Measure
```
./ave ref --lane talking <link> <link> ...
./ave ref                                   # measures any loose videos dropped in references/
```
Links use yt-dlp, the same as Link Watcher. Instagram often needs a login: `export WATCH_COOKIES_BROWSER=chrome`. If a link fails, ask him for a screen recording in `references/`. This is private study: do not republish or reuse the footage.

## 3. Watch
For each reference read `hook.jpg` (first 4 seconds) and `sheet.jpg` (the whole video), and `speech.opening` in `fingerprint.json`. Write `notes.md` next to it. Mark anything you cannot tell as unknown:

- **Hook**: what is seen, said and read in the first 3 seconds, and what question it opens
- **Structure**: beats with rough times
- **Captions**: size, position, colour, words per card, case
- **Graphics and b-roll**: what kind, how often, how they enter
- **Colour**: contrast, warmth
- **Why it works**: one sentence

What the numbers can and cannot tell you:

| Trust | Treat as a hint | Not measurable here |
|---|---|---|
| cut rate, shot length, dissolves, punch-ins, words per minute, gaps, silences, loudness, tempo | `cuts_on_a_sound` (speech hides effects), `bed_below_voice_db` (flattens when music is quiet) | which effects were used, how the mix feels |

## 4. Build
```
./ave learn <style-name> --lane talking --base punchy
```
Then set by hand what your eyes found: `captions`, `grade`, `structure.transition`, `sfx.per_min`. Take the warnings seriously: fewer than 5 references is a guess.

## 5. Prove it
Tell him three things: what his references have in common that he probably never noticed, where they disagree, and what you are choosing for him and why. Then re-cut something he has already seen in the new style, so he can judge it instead of imagining it. Log his reaction in `TASTE.md`.
