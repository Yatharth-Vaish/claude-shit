---
name: edit
description: Edit a video from raw footage into a finished export with cuts, sound design, captions, camera moves and graphics. Use when the user points at footage, asks to edit, cut or caption a video or make a reel or short, or gives notes on a version ("make it punchier", "the music is too loud").
---

# Edit

## 1. Load the taste
Read `TASTE.md`, `docs/craft.md`, `docs/plan.md`, and the style you will use. Styles: `punchy` (talking head), `cinematic` (slow, filmy), `walkthrough` (screen, gameplay, long form), plus anything learned in `styles/`.

## 2. Draft
```
./ave new <name> raw-footage/<file or folder> --style <style>
```
Hindi or Hinglish: `--lang hi`. No talking in it: `--no-speech`. Several takes: pass them all.

## 3. Read it like an editor
Read `projects/<name>/transcript.md`. Before touching the plan, write its `intent`: `{"promise", "turn", "key_line", "exits"}` as defined in craft section 1. If the transcript has errors that show up in captions, fix the words in `analysis-A.json`.

Settle every `CHECK` note by reading the words around it.

## 4. Direct
Edit `plan.json`, in this order:

1. **Cut.** Kill whole sentences, not just silence. Target 10 to 25% off the draft. Move the strongest line to the front if the opening is weak.
2. **Silence.** Where does the music stop? The draft guesses. Check that it picked the key line.
3. **Camera.** Punch only on the words that carry the point.
4. **Graphics.** Numbers become `stat`. Proof becomes an overlay. Look in `assets/` first, and tell him what is missing rather than faking it.
5. **Sound.** Every new visual gets a reason to be heard or a reason to stay quiet. Fill in `why`.
6. **Captions.** Hide them wherever a graphic says the same thing.

## 5. Check with your own eyes
```
./ave look <name> A12 s4 9.5     # then read projects/<name>/look.jpg
./ave cues <name>                # every event in order: look for pile-ups and empty stretches
./ave render <name> --draft      # then read projects/<name>/preview.jpg
```
Look for: captions over a face, a graphic over a caption, text at the bottom edge, cropped heads, three effects in one second, four seconds of nothing. Fix, and look again.

## 6. Deliver
`./ave render <name>` (add `--no-music` if he will use trending audio in the app). If any line says `FIX`, fix it or say plainly why it stays. Send him the file, then:

- the two or three decisions that shaped it, one line each
- the one moment to listen to, because you cannot
- the weakest part, honestly, and what would fix it

## 7. Learn
On every note he gives: change the plan, add a line to the `TASTE.md` log, and ask yourself whether it is about this video or all of them. If it is all of them, change the style JSON as well and say that you did.
