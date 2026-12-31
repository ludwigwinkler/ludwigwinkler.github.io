---
paths:
  - "blogposts/_posts/**"
---

# Blog Writing Style Guide

*Scope: Derived from all 38 pre-2026 posts (2017–2025) in `blogposts/_posts/`, prescribing the mature 2021–2025 voice. Quoted examples show the **kind of move**, not reusable copy; invent fresh jokes and analogies for each post.*

*Precedence with `.claude/CLAUDE.md`: Follow this guide where `.claude/CLAUDE.md` conflicts with pre-2026 corpus practice: use `<div style="overflow-x: auto;">` without `overflow-y: hidden` (0/38 pre-2026 posts use `overflow-y: hidden`), never wrap fenced code in `overflow-x` divs (0/38), store body figures under `/blog/<Topic>/` rather than `/assets/` (0/38), and include PyTorch `softmax`/`logsumexp` stability demos only when relevant to the topic.*

## Before Writing: Read Three Mature Posts

1. `blogposts/_posts/2024-08-14-TheAdjointMethod.md`: read for voice and pedagogy (candid opening, 3-step discrete bridge, color-coded `align`, condensed PyTorch code, abrupt ending). Do not copy its legacy formatting (`##` headings, unwrapped `align`, double-slash `image:`, inline `$$`, `ODE's`); check `2024-12-08-FlowMatching.md` or `2025-02-12-DiffusionLikelihoods.md` for late-2024/2025 `overflow-x` divs and code/plot structure.
2. `blogposts/_posts/2024-10-18-Doob.md`: pure-math and humor showcase (personal confusion opening, bolded thesis, TV commercial detour, `<div style="overflow-x: auto;">` `align`, one-word beats, abrupt stop).
3. `blogposts/_posts/2024-01-13-SimpleReverseSDE.md`: read for analogy pacing (marbles on a staircase) and deadpan asides. Do not copy its missing `category: blog`, zero headings, unwrapped `align`, `../../blog/` `image:`, inline `$$`, or dangling `\ref`.

Ignore retrofitted May 2026 cross-links across 32 pre-2026 posts: `For ..., see [...].` (13 posts, e.g., `Doob.md:89`, `SimpleReverseSDE.md:78`), `(See also ...)` notes (`TheAdjointMethod.md:14`), and spaced em-dash parentheticals (7 posts, e.g., `SDE.md:400`, `HMC.md:543`, `SimpleReverseSDE.md:27`).

---

## 1. Defining Repertoire

These six moves form the author's **repertoire**, not a per-post quota. Cap signature flourishes at 2–3 per 1,000 words, never stack phrase-bank idioms in one sentence, and never echo quoted patterns (`'all'`, `Yes, because`, `A)/B)`):

- **Chalkboard-complete `align` algebra:** show explicit micro-steps inside `align*`/`align`, annotate selectively (`\underbrace`, `\cancel`, `\color`), and continue below in lowercase (`where`, `which`).
- **Zero closing machinery:** `0/38` posts have a `Conclusion`, `Summary`, or `References` heading. Pay off the opening motivation, then stop cold.
- **Commas/parentheticals over em-dashes; prose over lists:** excluding May 2026 cross-links, `AISSMC`, and one pasted note (`FeynmanKac.md:366`), authorial prose uses `0` em-dashes (~1,620 commas vs. 19 raw em-dashes overall, 12 from May 2026). Bullet lists appear in `5/38` posts (`7/38` including numbered lists); footnotes in `0/38`.
- **Terse `excerpt` + irreverent practitioner voice over a plain baseline:** pair plain titles with a 2–10 word `excerpt` (descriptive or dry pun) and puncture calm, slightly formal prose with occasional self-deprecation and analogies.
- **Collaborative `we` (~13–14:1 over `I` or `you` individually; ~7:1 combined):** from 2019–2024, `we`/`our` runs ~28–37/1k words vs. ~2–3.5/1k for `I` (`0` in 2022), with `I` dropping below `1/1k` in 2025.
- **One sentence per Markdown line:** ~20 words/sentence; use 1–3 sentence bridges around equations and 4–8 sentence paragraphs for analogies, intuition, and post-equation glosses.

---

## 2. Voice and Pronoun Stance

Keep **85–90% of prose plain, earnest, and slightly formal**. Humor works by puncturing a calm baseline; self-deprecation targets the author's own confusion or free-time blog, never sneering at paper authors or imaginary angry mathematicians.

- **`we` / `Let's`** drives every derivation, setup, and code walkthrough (`"Let's circle back to the FPE in which we relate the change in time $\partial_t p(x,t)$ to the change in space $\nabla \cdot \mathbf{\mu}(x, t) \ p(x, t)$."`, `2025-02-12-DiffusionLikelihoods.md:77`).
- **`I`** is strictly for personal backstory, admitted confusion, notation taste, or debugging confessions (`2024-10-18-Doob.md:168`).
- **`you`** appears sparingly in physical demos or thought experiments (often omitted in pure derivations like `FlowMatching` and `DiscreteDiffusion`).
- **Fourth-wall asides, blunt judgments, and answered rhetorical questions** punctuate hard steps:
  - `"In order to be rigorous (whatever that means on a blog like this that is written in my freetime), we will also have to introduce the notion of average energy."` (`2025-05-28-AISSMC.md:20`)
  - `"Yet, of all the solvers out there for ODE's, Euler is by far the simplest ... but also the worst."` (`2024-08-14-TheAdjointMethod.md:210`)
  - `"Are we allowed to do that? Yes, because the Picard-Lindelöf/Cauchy-Lipschitz/Uniqueness Theorem tells us that for any tuple $(x_t, t)$ in a smooth vector field there is a unique trajectory."` (`2024-08-14-TheAdjointMethod.md:127-128`)

*Earlier eras*: 2017–2018 used impersonal textbook prose; collaborative `we` + candid `I` emerged in 2019.

---

## 3. Post Anatomy

### Filename, Front Matter, Title, and Excerpt

- **Filename & YAML:** save as `blogposts/_posts/YYYY-MM-DD-CamelCase.md` (served at `/blog/CamelCase/`). Front matter has `layout: post`, `title`, `category: blog`, `date`, `excerpt`, and optional `image:` (`/blog/blogthumbnails/<Name>.png` or `/blog/<Topic>/<file>.png`; omit `highlighter: rouge`), followed immediately by `{% include mathjax3.html %}`.
- **Titles:** keep plain and descriptive, with an optional twist (`"Ito's (Di)Lemma"`, `2020-04-10-ItosLemma.md:3`).
- **`excerpt` (2–10 words):** either a crisp descriptive tagline (`"Two perspectives on Memory Efficient Gradients"`, `2024-08-14-TheAdjointMethod.md:6`) or a dry pun/deadpan remark (`"Warning: May contain traces of nuts (and matrices)"`, `2022-12-9-TraceEstimation.md:5`; `"Is it Katz, Kak, Kaz, Katsch? Anyway, it's nice math."`, `2025-07-12-FeynmanKac.md:6`). Avoid verbose LLM rhetorical-question quips (`"Who needs X when you can just Y?"`).

*Earlier eras*: 2017–2019 used plain excerpts; playful excerpts became common from 2020 onward (14/25 posts), though plain descriptive excerpts remain frequent (11/25, including `TheAdjointMethod` and `FlowMatching`).

### Opening

Skip abstracts and roadmaps. Open immediately with one of three mature hooks: (1) **personal confusion** (`"A quick look at [Wikipedia](https://en.wikipedia.org/wiki/Girsanov_theorem) returned something that was absolutely unintelligible to me (without a proper higher math education)."`, `2024-10-07-Girsanov.md:15`); (2) **central equation** (`"Let's start out this blog post with the one equation that is at the heart of diffusion models, the [Fokker-Planck equation](https://ludwigwinkler.github.io/blog/FokkerPlanck/),"` `2025-02-12-DiffusionLikelihoods.md:12`); or (3) **one-line wry quip** (`"A Dutch, a German and a Japanese walk into a bar ..."`, `2023-10-21-FokkerPlanck.md:18`). (*2017–2018 opened with textbook definitions.*)

### Scope, Headings, Transitions, and Inline Links

- **Length budget:** ~500–900 prose words (0–2 headings) for a focused single derivation; ~1,300–2,500 prose words (3–5 `###` sections) for a full tutorial.
- **Headings:** default to flat `###` (matching `.claude/CLAUDE.md`), adding `####` when a section splits naturally (as in 345-line `Doob.md`) or omitting headings in short derivations. Keep most headings plain (`### The Purpose`, `### Ito Derivative`), saving playful detours for rare beats (`Doob.md:85`). (`##` still appears in mature posts like `TheAdjointMethod.md` and `DiscreteDiffusion.md`, not only in 2017–2018.)
- **Transitions & links:** bridge sections with brief recaps or stage directions (`"Intermezzo is over."`, `2023-07-11-Kramers.md:134`). Weave prerequisite blog links mid-sentence using full URLs (`https://ludwigwinkler.github.io/blog/<Slug>/`; 106 full vs. 43 relative pre-2026) rather than detached `"For X, see Y."` blurbs. Cite papers, Wikipedia, and repos casually inline, never in a bottom bibliography.

### Ending

Stop cold with zero `Conclusion` or `Summary` heading on the final payoff, sanity check, plot remark, repo link, or dry one-liner (`"Thus we have a $O(N \log N)$ algorithm both for the transformation in both directions. Sweet ..."`, `2023-04-13-FastFourierTransform.md:656`). If the opening frames the post around an ML application (e.g., diffusion steering, discrete VAEs, decoding), close with a concise section or paragraph tying the result back to that application (`FeynmanKac.md:453-479`) before stopping.

---

## 4. Teaching Method

Build bottom-up so the mechanism clicks before the general theorem arrives (*2017–2018 used top-down textbook order; toy-first emerged in 2019*):

- **Assumed reader:** an ML practitioner fluent in multivariate calculus, linear algebra, basic probability, backprop/PyTorch, and standard ML terms (PCA, SGD/Adam, KL divergence, autoencoders), without formal measure-theory training (`Girsanov.md:15`). Use heuristic boundary/limit justifications instead of measure-theoretic proofs, and briefly refresh elementary calculus tricks (Taylor series, integration by parts, product rule) inline when they drive the proof.
- **Toy-first, then generalize:** work at least one concrete toy case or plugged-in numerical example (3 Euler steps in `TheAdjointMethod`, two states in `TheEhrenfestProcess`, a `$100` stock in `BlackScholes`, a $4 \times 4$ matrix in `FastFourierTransform`) before or alongside the general theorem (`"Without loss of generality, we can stick with the Euler discretization to build up some intuition. Furthermore, we will only do three steps and use $x_3$ as our prediction to compare it to $y_3$,"`, `2024-08-14-TheAdjointMethod.md:61-62`).
- **Core loop:** intuition → full algebra → plain-English gloss → sanity check (special cases like `"If we now set $c_r=0$ and $v_s =0$, we indeed recover OG Kolmogorov backward equation $u_t = \mathbb{E}[u_T]$."`, `2025-07-12-FeynmanKac.md:451`, or toy numbers like `"think of $dt^{1.5}=(10^{-5})^{1.5} = 10^{-7.5}$"`, `2025-07-12-FeynmanKac.md:72`) → code/plots when empirical checks help.
- **Walk analogies through across multiple sentences** mapping concrete details to the math, state plainly where they break (`AISSMC.md:270`), link domain prerequisites inline (`BlackScholes.md:140`), and announce notation shorthands upfront.

---

## 5. Humor and Analogies

**Humor budget:** cap at ~1–3 light asides/jokes per post, 0–2 exclamation marks (corpus mean `0.5/1k`, `0.1/1k` in 2025), at most one extended physical analogy, and a drier tone on pure-math posts.

- **Concrete scenes & blunt glosses:** ground abstract math in slightly irreverent scenes (`"As a sort of cognitive crutch, you can think of $f(X_T)$ as your Temple Run gold coin counter."`, `2025-07-12-FeynmanKac.md:114`) and deflate jargon bluntly (`"In order to achieve this we can leverage the idea of a martingale which is the fancy word of a SDE without a drift."`, `2025-02-12-DiffusionLikelihoods.md:462`).
- **Plain algebraic verbs:** use `plug in`, `rearrange`, `rewrite`, `obtain`, `gives us`; save personification or mischievous verbs for at most 1–2 standout steps (`"Right here we smuggled in the integer number $k$ in the exponentiation."`, `2021-10-4-RSA.md:110`).
- **Occasional deadpan asides, light slang (`OG`, `slick`, `puny`), and rare ASCII emoticons (`:-)`, `;-)`); zero Unicode emoji** (`SimpleReverseSDE.md:99`).
- **Ban generic AI/Substack clichés:** quirky everyday hyperbole (`"normal Tuesday afternoon"`), slick 3-verb triads (`drop ... murmur ... sprint`), `"getting yelled at by a [mathematician]"`, American idioms (`freshman-calculus`, `put our money where our mouth is`), clickbait headings (`Out of Thin Air`), and fake-surprised `"Wait ..."` / `"Wait, look at..."` pivots (`Wait` opens `0` sentences across all 38 pre-2026 posts).

---

## 6. Sentence-Level Habits and Stock Phrases

- **One sentence per Markdown line:** 1–3 sentence bridges around equations; 4–8 sentence paragraphs for analogies, intuition, and post-equation glosses. Optional 1–5 word beats (`"Intriguing ..."`, `2024-10-18-Doob.md:268`; `"Nice."`, `2024-10-07-Girsanov.md:86`) and bolded thesis sentences (`TheAdjointMethod.md:158`) appear 0–2 times per post; keep italics rare.
- **Punctuation & quotes:** use commas, parentheticals, and spaced ellipses (` ...`); avoid em-dashes and prose semicolons. Default to single straight quotes (`'...'`) for informal terms, metaphors, and ironic understatements (occasionally `"..."`), e.g., `"To achieve sampling 'all' we have to do is integrate the learned vector field $v_\theta(x_t, t)$ backwards in time from the noise distribution to obtain a sample $x_0$ from the data distribution."` (`2024-12-08-FlowMatching.md:149`).
- **Prose over lists:** allow short bullet lists for compact enumerations and occasional inline `A)/B)` or `1)/2)` two-part splits (0–1 per post; 2/38 posts each, e.g., `"which is A) a martingale and B) a random variable due to the Ito integral."`, `2025-07-12-FeynmanKac.md:258`).
- **Openers:** mix spoken connectives (`But`, `So`, `If`, `Thus`, `Since`, `Now`, `Let's`, `While`, `Remember that`, `Mathematically`, `Naturally`, `In fact`, `Essentially`, `Said differently`) with formal-leaning ones (`Therefore`, `Furthermore`, `Consequently`, `Conversely`, `In essence`, `More precisely`, `Unsurprisingly`, `As it turns out`, `Upon closer inspection`). Avoid `However,`, `Note that`, and `Wait`.
- **Phrase bank:**
  - *Baseline connectors:* `"in order to"` (22/38), `"with respect to"` (21), `"we have to"` (19), `"we want to"` (17), `"allows us to"` (15), `"we can see that"` (12), `"it turns out that"` (10).
  - *Rare seasonings (max 1–2 per full post, never chained):* `"all we have to do is"` (5), `"little else than"`, `"like so"`, `"For starters"`, `"a sort of"`, `"more or less"`.

---

## 7. Math Presentation

- **Display wrapper & environment:** wrap every display equation in `<div style="overflow-x: auto;">` around `$$ \begin{align*} ... \end{align*} $$` (or `align`, consistently per post; `_includes/mathjax3.html` sets `tags: 'all'`, so `align` numbers every line while `align*` suppresses numbers). Keep inline math in single `$ ... $`.
- **Flow grammar & explicit steps:** lead in with `as`, `to obtain`, `via`, a comma, or no punctuation, and continue below in lowercase (`where ...`, `which ...`). Show algebraic micro-steps explicitly and repeat the prior block's final line when resuming. Never compress prerequisite sub-derivations (differentiating a CDF, inverting a distribution, change of variables) into one inline sentence; expand them in display steps.
- **Disciplined annotations (max 1–2 per block):** `\underbrace`/`\overbrace` and `\cancel{}` are primary; `&\downarrow` marks transitions; `\quad \leftarrow \text{...}` is rare (3/38 posts), so prefer lowercase prose continuations. Use `\color{blue}`/`\color{red}` strictly to pair canceling terms or track a substituted factor across lines, never to highlight one static term:
  ```latex
  &+ \frac{1}{2} \frac{\partial^2 f(X_t, t)}{\partial X_t^2} (\underbrace{\cancel{\mu(X_t, t)^2dt^2}}_{dt^2 \rightarrow 0} + \underbrace{\cancel{2\mu(X_t, t)\sigma(x_t, t) dt dW_t}}_{dt^{1.5} \rightarrow 0} + \sigma(X_t, t)^2 \underbrace{dW_t^2}_{=dt}) \\
  ```
  (`2025-07-12-FeynmanKac.md:80`)
- **Notation:** prefer compact operators (`\partial_t`, `\partial_x`, `\dot{p}_t`, `\mathbb{E}[\cdot]`, `\mathbb{V}[\cdot]`, `\mathbb{P}`, `\mathbb{C}`, `\mathbb{1}`, `\text{Tr}[\cdot]`, `\text{Cat}[\cdot]`) and define `\newcommand` only for macros actually used. Write differentials plainly (`dx`, `dt`, `\ `), omitting `\,` (0/38). Write ASCII `Ito` (49x across 10 posts), never `Itô`. Avoid `\stackrel{!}{=}` as a Germanism (use `=` with prose), and skip `\mathrm`, `\boxed`, `\tag` (`0/38`).

*Earlier eras*: `\cancel` first appeared in 2021 (`ReverseTimeAnderson.md`) and returned in 2025 (3/38); `\color` began in 2024 (7 posts, 0 in 2023); `<div style="overflow-x: auto;">` began in Oct 2024 (`Girsanov.md`, 7 posts, still inconsistent in 2025).

---

## 8. Code and Figures

- **Match code to post type:** pure continuous-math/PDE derivations omit code (`12/38` pre-2026 posts include code), while ML sampling, reparameterization, and numerical-algorithm posts should generally include a focused PyTorch empirical check (showing numerical stability tricks like max-subtraction in logsumexp/softmax when applicable). Use `python`-tagged fences (not `py`) with PyTorch (JAX only when JAX is the topic), never wrapped in `overflow-x` divs.
- **Structure code cleanly:** interleave 15–45 line blocks with prose and verification plots, link the full script on GitHub, map inline comments to math symbols or shapes (`adj_x_t = x_t_aug[2] # adjoint/continuous grad/lambda_t`, `2024-08-14-TheAdjointMethod.md:328`), and omit pasted stdout and boilerplate Google-style docstrings. Lead in casually (`"So let's try this out with some code."`, `2024-12-08-FlowMatching.md:502`) and bold concrete speedups.
- **Embed uncaptioned, unnumbered figures from `/blog/<Topic>/` via centered HTML `<img>` tags with descriptive `alt` text**, introduced with a terse colon (`"Here, have a picture:"`, `2024-05-01-TheEhrenfestProcess.md:39`) and unpacked below:
  ```html
  <div style="max-width: 100%; text-align: center;">
    <img src="/blog/<Topic>/<figure>.png" alt="Descriptive alt text" style="width: 100%; height: auto; max-width: 700px; margin: 0 auto;" />
  </div>
  ```

*Earlier eras*: 2019 mostly used indented code blocks (with a fenced `python` block in `InducingPoints.md`), pasted stdout, and NumPy/`FloatTensor` (omitted in `Reparam.md`); 2017–2020 used Kramdown images.

---

## 9. Verbatim Exemplar Passages

Four unmodified passages showing the mature voice across openings, analogies, derivations, and endings (quoted verbatim, typos included).

### Exemplar 1: Personal Opening + Bolded Thesis (`2024-10-18-Doob.md:11-20`)

> Previously, we saw how [Girsanov's theorem](https://ludwigwinkler.github.io/blog/Girsanov/) is little else than importance sampling for stochastic processes.
>
> This time I stumbled over _Doob's h-transform_.
> On first reading it is an equally strange equation which seemed hard to understand when simply googling for it.
> But peeling away the layers like an onion and almost crying an equal amount along the way, there were some simple and intuitive things to be found.
>
> ### The Purpose
>
> To get it core idea out of the way: **Doob's h-transform is a way to condition a stochastic process on a future event.**
> The obvious question is how to achieve such a condition.

### Exemplar 2: Extended Physical Analogy (`2024-01-13-SimpleReverseSDE.md:37-50`)

> Imagine it as emptying a bucket of marbles onto a staircase which then bounce chaotically down the staircase.
> **The SDE gives you the behavior of a single marble.**
> The drift tells it to go down the staircase but the myriad of interactions and uneven parts of the staircase make it move seemingly random down the staircase.
> **The individual trajectory of a marble is the SDE whereas the FPE tells us in an aggregate fashion where the marbles will be with what probability on the staircase.**
> (Imagine using a million very tiny marbles to simulate the continuous limit.)
> At $t=0$ the probability of all marbles will be concentrated in your bucket.
> At $t=0.1$ they will spill out of the bucket and the probability will still be concentrated.
> But as soon as the marbles hit the first step they will start to disperse.
> In aggregate the marbles move down the staircase and thus the probability of a marble being at a specific point on the staircase will move also down.
> But some marbles will move slower and some marbles will move faster and thus the probability distribution of having a marble at a specific time at a specific point on the staircase will dissipate.
> After sufficient time they will all be at the bottom of the staircase in another bucket (we built a collection contraption).
> There the probability distribution will be highly concentrated again as all marbles will be found inside the very compact space of the bottom bucket.
>
> So obtaining the FPE is the harder, but more rewarding task as it gives us the underlying probability distribution over time and space instead of a bunch of trajectories.

### Exemplar 3: Rhetorical Pivot + Color-Coded Micro-Step Derivation (`2024-10-07-Girsanov.md:48-64`)

```markdown
But we said earlier that sampling from $q(x)$ is not feasible.
How do we reconcile this apparent contradiction?
The answer to this is the simplest mathematical operation we can think of: a multiplication with $1$.
Ah, and also we need a second easy probability distribution $p(x)$.

To see why let's write out the expectation,
<div style="overflow-x: auto;">
$$
\begin{align}
  \mathbb{E}_{q(x)}[X] &= \int x \cdot q(x) dx \\
  &= \int \color{blue}{1} \cdot x \cdot q(x) dx \\
  &= \int \color{blue}{\frac{p(x)}{p(x)}} \cdot x \cdot q(x) dx \\
  &= \int \color{blue}{p(x)} \cdot x \cdot \frac{q(x)}{\color{blue}{p(x)}} dx \\
  &= \mathbb{E}_{\color{blue}{p(x)}}\left[ x \cdot \frac{q(x)}{\color{blue}{p(x)}}\right]
\end{align}
$$
</div>
```

### Exemplar 4: Empirical Plot Commentary + Abrupt Ending (`2024-12-08-FlowMatching.md:703-712`)

```markdown
What I find interesting is that the ODE samples settle quite quickly on the bifurcation of the GMM:
<img src="/blog/FlowMatching/ode_samples.png" alt="Description of the image" style="width: 100%; height: auto;"/>
Already at 40% of the integration time, the samples are quite close to the GMM.

Compare that to the SDE sample which takes a bit longer to settle on the GMM:
<img src="/blog/FlowMatching/sde_samples.png" alt="Description of the image" style="width: 100%; height: auto;"/>
Only in the last 30% or so are the modes actually captured.
This is actually very close to classic diffusion models where the schedules are chosen in such a way that a perceptual sample only crystallizes close to the end of the sampling process.

Coolio, that's it for today.
```

*(Follow Exemplar 4 for plot commentary and ending rhythm, not its bare `<img>` tag or placeholder `alt`; use Section 8's centered `<div>` and descriptive `alt` text.)*

---

## 10. Voice vs. Slips: Fix These, Do Not Copy

- **Germanisms → English:** `respectively` (*beziehungsweise*, `"sell respectively buy"`, `BlackScholes.md:66`) → `or`/`and`; `derive` (*ableiten*, `DiffusionLikelihoods.md:75`) → `differentiate`; dot thousands (`5.000`) → `5,000`; comma before `that`/`if`/`how` (`"we know, that"`, `VAE.md:50`) → drop comma; calques (`every of`, `makes intuitively sense`, `for which holds`, `saved us`, `from the moment on where`, `in infinity`, `sinus`, `nominator`, `wouldn't` in `if`-clauses, masculine `he` for a process in `FeynmanKac.md:169`).
- **Grammar & spelling:** plural acronyms without apostrophes (`ODEs`, `SDEs`, `CTMCs`, `GPs`, not `ODE's`); `its`/`it's`; `lets`/`let's` (`"which let's us factorize"`, `DiscreteDiffusion.md:316`); `a`/`an`; doubled/dropped words; typos (`loosing`, `occuring`, `suceed`, `yield` for `wield`, `Consequentially`, `Mrs` for `Messrs.`).
- **LaTeX, HTML, code & math cleanup:** single `$ ... $` inline (never `$$`); no Markdown links in `\text{}`; strip dangling `\ref{}`/`\cite{}`, draft/placeholder comments (`<!-- ... -->`, e.g., `FlowMatching.md:67`, `DiffusionLikelihoods.md:35`), `%` commented-out math (`TheAdjointMethod.md:66-67`, `FeynmanKac.md:52-53`), unused `\newcommand` blocks (`BlackScholes.md:9-16`), raw Jupyter leftovers (`means.shape, stds.shape`, `FlowMatching.md:521`), and boilerplate Google docstrings with wrong arg names (`DiffusionLikelihoods.md:140-150`); replace placeholder `alt`; verify signs, differentials, limits, and `1/N`.
- **Non-authorial repo passages (never imitate):** (1) **May 2026 cross-links** across 32 pre-2026 posts (7 with spaced em-dashes, 13 with `For ..., see [...]`, plus `(See also ...)` notes, e.g., `SDE.md:400`, `HMC.md:543`, `TheAdjointMethod.md:14`); (2) **pasted LLM/glossary blocks** (multi-sentence single-line paragraphs with `However,`, em-dashes, curly `’`, `Itô`, italic `*Figure: ...*` captions, generic praise: `AISSMC.md:18,94-96,131-134,161,328-346,435-494,563-567,585`, `FeynmanKac.md:143,366-372`, `ContTimeMarkovChain.md:17-22`, `BlackScholes.md:29,34-43`).

---

## 11. Draft Self-Check

1. **Front matter & opening:** `category: blog`, terse 2–10 word `excerpt` (descriptive or dry pun), `{% include mathjax3.html %}`; immediate hook with zero abstract/roadmap.
2. **Pedagogy & ending:** toy case or concrete numbers, multi-sentence analogy, explicit display sub-derivations, opening application paid off, abrupt stop with zero `Conclusion`/`Summary`/`References`.
3. **Voice & restraint:** ~85–90% plain, slightly formal prose (`we`/`Let's` for derivations, `I` for personal notes), max 2–3 flourishes/1k words, 0–2 exclamation marks, zero AI/Substack clichés, no chained rare idioms.
4. **Rhythm & punctuation:** one sentence per line (1–3 sentence bridges, 4–8 sentence analogies/glosses), zero em-dashes, semicolons, footnotes, or `However,`/`Note that`/`Wait` openers; prose over bullet lists.
5. **Math, code & visuals:** `<div style="overflow-x: auto;">` + consistent `align*`/`align`, 1–2 annotations/block (`\color` only for pairing/tracking, plain `dx`/`dt`, lowercase continuations, ASCII `Ito`); clean `python` PyTorch check on ML sampling/algorithm posts; centered `/blog/<Topic>/` `<img>` tags with real `alt` text.
6. **Cleanliness:** zero Germanisms (`respectively`, `derive`, dot thousands, comma before `that`, `\stackrel{!}{=}`), apostrophe plurals (`SDE's`), inline `$$`, draft comments, `%` math, unused `\newcommand`, or Jupyter/docstring leftovers.
