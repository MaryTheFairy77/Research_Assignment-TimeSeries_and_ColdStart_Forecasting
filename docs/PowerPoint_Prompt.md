# PowerPoint prompt: cold-start forecasting presentation

*Editable version (the one to tweak): https://claude.ai/artifact/GJrPNv2mh4B6YBdQbubLMN. This file is a snapshot of it from 9 Dec 2026. Paste everything below the line into a new chat, and add your example decks where it says so.*

---

You're helping me build the slides for my research presentation **today (9 Dec 2026)**: *Time Series Forecasting: Cold Starts, Contemporary Models and Forecast Performance*. It's a **15-minute talk plus Q&A** to actuaries, data scientists and quants. Speed and clarity matter more than polish. Work autonomously; only stop if you're truly blocked.

## What to read first

- **Repo:** https://github.com/MaryTheFairy77/Research_Assignment-TimeSeries_and_ColdStart_Forecasting (branch `master`). Read it, but don't edit anything except saving the deck where I say below.
- **`docs/Script.docx` is the backbone.** It's the final 15-minute script (about 920 words). The slides follow it section by section, and every `[Slide: …]` cue in it is a slide or a build.
- **`docs/Research Assignment Draft.docx`** has my full research notes, for backup slides and Q&A.
- **`/src`** has the practical example: the code, results and charts. Every number on a slide must come from there, and you should flag anything in the script that doesn't match.
- **The project doc `claude/cold-start-gaps.md`** is my list of fixes. Nothing on a slide should say anything in its "Fix" column.
- **Examples I like:** [attach or link the example decks here, and say what you like about each one].

## What I want the slides to look like

These come straight from my notes while rehearsing:

- **Visuals, not words.** I'll do the talking, so keep it to about 15 words per slide at most. If I'd read it out, it doesn't go on the slide.
- **Equations are pictures I point at, not things I say.** Prophet's y(t) = g(t) + s(t) + h(t) + ε, with an arrow from each term to its component plot.
- **Growing dots for local → global → foundation.** Lots of small separate dots (one model per series), then one big cloud (one store-wide model), then an even bigger cloud (pretrained on millions of series). This is the visual spine of the middle of the talk.
- **Smoothie shop for cold start.** A new flavour (a star) among the existing smoothies, with its nearest neighbours highlighted and their launch curves borrowed as the forecast.
- **Interpretability gets a big slide.** A trade-off picture with interpretability on one axis and accuracy and scale on the other, with classical methods at the interpretable end and global and foundation models at the scale end.
- **Error metrics go with the practical, not before it.** One slide with the formulas on the board and a one-line "use it when / avoid it when" for each, which I won't read out. Then why I chose WAPE, plus bias (over-forecasting means dead stock, under-forecasting means stockouts).
- **Challenges come first.** Right after the title: one sales series with trend, seasonality and noise labelled, then five icons (cold start, lots of zeros, many related series, different horizons, cost and explainability).
- **One colour per approach, used everywhere:** 🔵 local classical, 🟢 global LightGBM, 🟠 Prophet, ⚪ Chronos (foundation). The same colours in the diagrams and the result charts.
- **Style:** clean and minimal, professional enough for actuaries and quants, with plenty of white space and one idea per slide.

## Slide list (follows the script)

1. Title
2. Why real-world forecasting is hard: the labelled series, then the five challenge icons
3. Cold start: three boxes, true cold start → few-shot → warm start
4. The smoothie shop KNN visual
5. Borrowing information: LightGBM on attributes, and ZIG-MC as "whether × how much"
6. Local → global: small dots → one big cloud (the pooled "store model")
7. Foundation models: the even bigger cloud, TimesFM / Chronos / TimeGPT, and "zero-shot ≠ zero data"
8. Prophet: the equation with arrows to its components
9. Classical methods: the interpretability vs scale trade-off
10. Practical setup: M5 in one line, and simulated launches with k = 0–6 months of history
11. How I measured it: the metric formulas, plus why WAPE and why bias
12. Results: WAPE by approach, and error against months of history
13. Conclusion: problem characteristic → approach (new items → global with attributes; lots of zeros → whether/how-much methods; long, stable history or needs explaining → classical)
14. Questions
15. Backup slides for Q&A: the full metrics table, Prophet's claims vs independent evidence, validation design, and limitations (one dataset, no significance test, foundation-model scores may be flattering)

## Output

- **A PowerPoint (.pptx) file I can edit,** saved to `docs/Presentation.pptx` on my laptop. Don't commit it; I'll do that.
- **Speaker notes on every slide** with that slide's lines from the script, word for word.
- Draw the charts from the actual results in `/src`, in the colours above.
- Show me the first three slides before building the rest, so I can redirect the style early.

## How I want you to work

- Keep messages short.
- Tell me straight away if a number or claim in the script doesn't match the results.
- If something would take too long, give me the simple version first and offer the fancier one after.
