---
paths:
  - "blogposts/_posts/**"
---

# Writing a new blog post in this author's voice

Read this before drafting or rewriting a post in `blogposts/_posts/`.

**Basis:** the author's posts dated before 2026. Posts from 2026 on are excluded on purpose. The rules describe the mature style (2021-2025); 2017-2018 tutorials are impersonal thesis prose with literal titles and textbook openings, and are not a model. Front matter, the MathJax include and the scroll wrapper are in `.claude/CLAUDE.md` under "Writing blog posts".

**Target:** write like a colleague working it out at a whiteboard. Friendly and exact, every step on the board, a joke in passing, done when the result is up.

**Citations:** `quote` [Slug] is verbatim, typos included, from `blogposts/_posts/<date>-<Slug>.md`. Quotes show habits, not templates: borrow at most one quoted sentence frame per post (connectives are free) and no gimmicks such as `Herr ...`. Invent fresh jokes, analogies and anecdotes.

## Read these three posts first

1. `2024-05-01-TheEhrenfestProcess.md`: personal opening, jokes inside technical sentences, bold takeaways, annotated math.
2. `2024-10-18-Doob.md`: an opening that chains from the previous post, playful section headings, line-by-line derivation. Skip "Commercial 2" after its first sentence; it reads unlike the author.
3. `2025-07-12-FeynmanKac.md`: a game analogy that returns after the formula, a staged reveal, slang. Skip the pasted-sounding block on why Ito's lemma does not apply to the exponential integral, and the figure caption.

## 1. Voice

**Facts about the author come from the human.** Anecdotes, "my work", friends, papers and opinions belong to a real person. Before drafting, ask the human how they ran into the topic, what was hard and what they think. With no answer, omit those sentences, open cold (section 3) and keep "I" for choices visible in the post.

- **Derive with "we" and "let's".** `Fundamentally, we're working with ODE's here.` [TheAdjointMethod] "We" outnumbers "I" about 15 to 1.
- **Use "I" for how you got here, what you prefer and what you suspect.** `I like my parentheses to clearly delineate what operator we apply to what.` [RSA] `I have the very substantiated hunch` [ContTimeMarkovChain]
- **Use "you" for thought experiments and analogies.** `Imagine that you have a GPU with 40GB of memory` [TheAdjointMethod] A pure derivation needs no "you".
- **Say what was hard, simplified or sloppy.** `On first reading it is an equally strange equation which seemed hard to understand when simply googling for it.` [Doob] `(whatever that means on a blog like this that is written in my freetime)` [AISSMC]
- **Ask the reader's question, then answer it on the next line.** `What to do then?` [ContTimeMarkovChain] `So how do we solve this equation?` [FeynmanKac]
- **Drop asides and confessions in parentheses.** `(Hey, I ain't no mathematician, but at least the math checks out)` [RSA]
- **Show modest delight at a result.** `Powerful stuff right there.` [ContTimeMarkovChain] `Isn't math convenient?` [FeynmanKac]

## 2. Humor and analogies

These are options, not a checklist. At most one quip per 200 words of prose (title, excerpt and headings count), never two in a paragraph. One personification and one German or Austrian nod are plenty. Most paragraphs are plain explanation.

The author's jokes are blunt, slightly clumsy throwaways: `Nice, free money.` [BlackScholes] `(thanks, Fed)` [BlackScholes] Delete balanced punchlines and objects that greet or befriend each other; do not polish them.

- **Drop a one-phrase dry remark mid-derivation, then go straight back to the math.** No setup, no explanation. `(loud, surprised gasp! How shocking, dear!)` [SimpleReverseSDE] `coincidence, I think not!` [TheAdjointMethod]
- **Treat a mathematical object or mathematician as a character, in one plain phrase.** `Just wait until the Jacobian joins the party down below.` [TraceEstimation] `Now, we'll hand over the calculations to Ito-san` [DiffusionLikelihoods] `the delta is a weird beast` [Kramers]
- **Use slang and homely idioms for technical events.** `That is a big no-no for JIT compilation` [ContTimeMarkovChain] `Let's get the horse out of the barn` [FastFourierTransform]
- **Borrow from pop culture and German or Austrian life.** `In 2008, Katy Perry famously declared that it's 'Hot 'n Cold'.` [AISSMC] `sample a bit of Kaiserschmarn & Sissi noise ... I mean Wiener noise` [TheEhrenfestProcess]
- **Tease a discipline now and then.** `Since mathematicians are lazy by nature` [Doob]
- **Carry the hardest idea with one concrete scene or game**, told in plain sentences that map its parts to the math (exemplar B). Walk it with the randomness off, then on: `If the coin positions stay fixed` ... `But now the stochastic part` [FeynmanKac]. Details of the mechanism are welcome; atmosphere (drinks, feelings, scenery) is not. Where a formula follows, bring the scene back once after it (exemplar C). A short version also works: `passes out publicly an abundance of **open** locks to which only he has the key` [RSA]
- **Put loosely meant words in single quotes.** `we will 'diffuse' more` [SimpleReverseSDE] `'just' space` [TheAdjointMethod]

The heavier the derivation, the shorter each touch.

## 3. Shape of a post

### Title and excerpt
- Make the excerpt a pun, a cultural nod or a cheeky tagline: `Warning: May contain traces of nuts (and matrices)` [TraceEstimation] `Mr. Fokker and Mr. Planck, meet Ito-San` [DiffusionLikelihoods] `Wrong Direction, buddy` [Doob] A plain list of topics is the fallback.
- Only one of title and excerpt jokes. If the excerpt is the joke, the title is just the name: `Feynman-Kac` [FeynmanKac] `The Reparameterization Trick` [Reparam]. If the title puns, keep the excerpt plain: `Ito's (Di)Lemma` [ItosLemma] `Guten Tag, Herr Ehrenfest. You seem to be living in two worlds?` [TheEhrenfestProcess]
- No "X, or: Y" titles.

### Opening
Start inside the subject, with the first sentence already doing work. Pick one:

- **The route in** (most distinctive; needs a real story): how you ran into it, that the explanations were hard, and a one-line mission. `One of the things that kept me from working on stochastic processes in discrete spaces was their somewhat unintuitive definition.` [TheEhrenfestProcess] `For that reason I'm going to add my two cents to this topic with this blog post.` [TheAdjointMethod]
- **Cold on the object**: the central definition or equation. `Let's start out this blog post with the one equation that is at the heart of diffusion models` [DiffusionLikelihoods] `Let us have a stochastic process` [DiscreteDiffusion]
- **Why it is in the air**: `Recently there has been quite some interest in the idea of _Feynman-Kac Steering_.` [FeynmanKac]

A bar joke may precede the cold start: `A Dutch, a German and a Russian walk into a bar ...` [Kramers] Hand over to the theory in one line, `So let's dissect the theory.` [FeynmanKac], and leave the structure to reveal itself.

### Sections
- Use few `###` headings, or none in a short post. Make most of them short noun phrases in Title Case and let one be chatty: `Modulo: The Secret Sauce of RSA IMHO` [RSA] `Stein is entering the picture` [TraceEstimation] `We will continue right after these commercials` [Doob] A lone heading is a plain noun phrase. Headings do not repeat the title's joke.
- Open a section by recalling what we have and naming the next piece: `So far we have only talked about` [FlowMatching]
- End a section on the gap the next one fills: `Enter Wiener processes ...` [SDE] `And this is where we finally get to the main RSA algorithm.` [RSA]

Older and some 2024-2025 posts also use `##` or `####`; write new posts with `###`.

### Ending
Stop within a sentence or two of the last display (an application or code section runs longer): the `which is ...` line, then at most one of:

- the result: `which is the Fokker-Planck equation!` [FokkerPlanck]
- what it buys: `Consequently, this also tells us the price of the specific option $V(S, t)$ given a specific stock price $S$.` [BlackScholes]
- a practical remark or caveat: `which should be of little importance to the prediction task during sampling.` [DiscreteDiffusion]
- a return of the analogy
- one casual line: `Coolio, that's it for today.` [FlowMatching] `Cha-Ching Baby ...` [RSA]

"Conclusion" headings and reference lists are absent. Closing recaps and outlooks are rare (SDE, BayesNMF, the end of FeynmanKac); don't add them.

## 4. Teaching method

- **Name the obstacle, then bring the fix.** `This poses a problem because` [DiscreteDiffusion] `But there is a trick we can apply` [DiscreteDiffusion]
- **Solve the small case first, then generalise.** Discrete before continuous, one dimension or three steps before many. `Without loss of generality, we can stick with the Euler discretization to build up some intuition.` [TheAdjointMethod]
- **Put real numbers in, compute with them in a display, then say where the toy breaks.** `Let's pick three samples` [Reparam] `But here our simplified example breaks down` [AISSMC]
- **Restate each key equation in plain words right after it.** `All that the equation above states is that` [DiscreteDiffusion] `Said more succinctly,` [Doob] Never announce it with "In plain words". State the post's main claim at most twice: where you announce it and where you prove it.
- **Name the goal or the trick before using it.** `The goal is therefore to express` [DiffusionLikelihoods] `Applying the log derivative identity` [SimpleReverseSDE]
- **Link every object in the recipe to the one in the proof.** If the recipe draws or computes one thing and the proof uses another, show the line connecting them before relying on it.
- **Optionally bold a takeaway as a whole sentence**, at most about three per post; most posts have none. Bolding a term where it is defined is also fine. `**Doob's h-transform is a way to condition a stochastic process on a future event.**` [Doob]
- **Anchor the new thing to a known one.** `what machine learners call importance sampling` [Girsanov] `This is in fact a continuous normalizing flow.` [DiffusionLikelihoods] Before drafting, `ls blogposts/_posts/`; name and link inline the post whose trick the new one extends.
- **Assume calculus, probability, SDEs and ML basics.** Explain outside fields (finance, number theory) from scratch, and link the author's own posts instead of re-deriving: `Earlier on this blog we learned` [ReverseTimeAnderson]

## 5. Math

- **Make each display part of a sentence.** Lead into it with a comma, a colon, "to obtain", "like so" or nothing. Afterwards either continue with "which" or "where" (about a fifth of displays) or start a new sentence that reads off the result (most common). `to obtain a later value $x_T$,` [TheAdjointMethod] `which is the definition of a martingale.` [Doob]
- **Show every step, one algebraic move per line**, in `$$` with `align` or `align*`, even for a single equation. State even trivial vanishings: `is always equal to zero as nothing gets added to the integral.` [FeynmanKac]
- **Annotate inside the equation**, with a few words:
  - name a term: `\underbrace{...}_{\text{drift}}`, `\overbrace`
  - kill a term: `\underbrace{dt^2}_{=0}` [FokkerPlanck], `\cancel`
  - follow a term: `\color{blue}{\tau(t)}` [SimpleReverseSDE]
  - impose a condition: `\stackrel{!}{=} 0`
  - name the move: `\quad \leftarrow \text{discrete approximation}` [TheAdjointMethod], `\downarrow`, `\updownarrow`
  - mark the unsolved piece: `_{?}`
- **Write inline math with single `$`.** Define macros such as `\denom` at the top of the post when a derivation repeats them.
- **Inline math passes through Markdown.** Write `\mid`, never `|` (`\lvert \rvert` for absolute values, `\Vert` for norms), `\\{ \\}` for braces and `^\ast`, not `^*`. If two subscripts on a line turn into italics, use inline `$$...$$`, where braces stay `\{ \}`.
- **Announce abbreviated notation.** `In order to make the notation a bit easier we'll shorten the notation to` [FeynmanKac]

## 6. Sentences and stock phrases

- **One sentence per source line**, in paragraphs of 1-4 sentences; about half are a single sentence.
- **Average about 18 words.** Chain with "which" and "such that", then land a short flat one: `Just a plain conditional probability.` [Doob] `Plain and simple.` [TraceEstimation]
- **Punctuate with commas, parentheses, colons and a spaced ellipsis.** The prose has no em dashes and almost no semicolons. `Euler is by far the simplest ... but also the worst.` [TheAdjointMethod]
- **Keep "!" for a payoff** and a `:-)` or `;-)` for at most one spot.
- **Join with these connectives:** "Thus", "So", "But", "Now", "Namely", "In order to", "In fact", "Fundamentally", "It turns out that", "Next,", and "such that" where "so that" or "with the property that" fits. "Moreover" and "Hence" never open a sentence, "However" rarely does.
- **Reuse the author's turns of phrase sparingly:** `little else than` [Doob] `All that the augmented flow matching model does is` [DiffusionLikelihoods] `The astute reader will have noticed` [AISSMC] `Let's get coding:` [ContTimeMarkovChain]
- **Soften and use contractions:** "quite", "a bit", "essentially", "kind of", "sort of", "simply", "nifty"; "we'll", "can't", "let's". `This is kind of big news` [TheAdjointMethod]

## 7. Length, code, figures, links

- **Aim for 1,000-2,200 words of prose** unless asked otherwise.
- **Add code when something can be run.** A recipe the reader can sample or time gets a short snippet after the math, which you ran, with its printed output; pure derivations stay math only. Use `torch`; use `jax` only when the post is about a JAX feature or the human asks for it. Use `python` fences, introduced by one line: `Let's define the flow matching model and the loss function:` [FlowMatching]
- **Explain stabilisers.** When your code needs one (logsumexp max subtraction, log-space products, jitter, an epsilon in a denominator), say why in prose and show it, as [Sinkhorn] does.
- **Comment inside the code, chattily:** `'''Single function transformation makes things go vroooom'''` [ContTimeMarkovChain] Report what you measured: `That's a **50X** speed up` [ContTimeMarkovChain] Quote outputs and timings only from a run.
- **Introduce a figure in prose, then read it aloud.** Skip captions and numbering. `Here, have a picture:` [TheEhrenfestProcess] `We draw a series of conclusions from the plot above:` [Girsanov] Put files in `blog/<Topic>/` and embed them as `<img src="/blog/<Topic>/x.png" alt="..." style="width: 100%; height: auto;"/>`.
- **Link own posts inline** as `https://ludwigwinkler.github.io/blog/<FilenameWithoutDate>/`.
- **Credit people and papers inline**, by name and title: `(shout out to my co-author Lorenz Richter)` [TheEhrenfestProcess]
- **Write prose instead of bullets.** A short list is fine for an algorithm or opening questions.
- **Add no emoji** unless asked.

## 8. Exemplars

Copy the move, not the grammar or the math.

### A. Opening from the previous post to the mission [Doob]

`This time I stumbled over` is a fact about the author; do not reuse it.

```markdown
Previously, we saw how [Girsanov's theorem](https://ludwigwinkler.github.io/blog/Girsanov/) is little else than importance sampling for stochastic processes.

This time I stumbled over _Doob's h-transform_.
On first reading it is an equally strange equation which seemed hard to understand when simply googling for it.
But peeling away the layers like an onion and almost crying an equal amount along the way, there were some simple and intuitive things to be found.

### The Purpose

To get it core idea out of the way: **Doob's h-transform is a way to condition a stochastic process on a future event.**
The obvious question is how to achieve such a condition.
```

### B. A physical analogy, mapped to the math, abridged [SimpleReverseSDE]

```markdown
Imagine it as emptying a bucket of marbles onto a staircase which then bounce chaotically down the staircase.
**The SDE gives you the behavior of a single marble.**
The drift tells it to go down the staircase but the myriad of interactions and uneven parts of the staircase make it move seemingly random down the staircase.
**The individual trajectory of a marble is the SDE whereas the FPE tells us in an aggregate fashion where the marbles will be with what probability on the staircase.**
At $t=0$ the probability of all marbles will be concentrated in your bucket.
At $t=0.1$ they will spill out of the bucket and the probability will still be concentrated.
But as soon as the marbles hit the first step they will start to disperse.
After sufficient time they will all be at the bottom of the staircase in another bucket (we built a collection contraption).
```

### C. A game analogy that pays off after the formula [FeynmanKac]

```markdown
As a sort of cognitive crutch, you can think of $f(X_T)$ as your Temple Run gold coin counter.
You always start from the same starting point $x_t$ and you always do the same 5 moves in the time $\Delta t$.
If the coin positions stay fixed and you do the same five moves every time you run, you'll always get the same score $f(x_T)$ at the end.
This is what the deterministic part models.
But now the stochastic part keeps on changing the gold coin positions.
Even for a fixed score $f(x_t)$ and deterministic moves/dynamics, you final gold coin score $f(x_T)$ will vary.
Sometimes you'll get a lot of gold coins, sometimes you'll get none.
So essentially, your gold coin score $f(X_T)$ now is a random variable.
```

After the equation for the expected value, the analogy returns (its `$f_T(x_T)$` is a slip for `$f(x_t,t)$`):

```markdown
where the expectation how likely a state $X_T$ is given the current state $x_t$ is given by the stochastic process $p(X_T | x_t)$.
So $f_T(x_T)$ gives you an estimate of how much payout at the end you'll get midway through your Temple Run.
```

Later, the key step of the derivation is staged as a reveal over three one-line paragraphs, starting with `And now comes the important step ...` and ending on `... we take the expectation.`

### D. A side tool, introduced with voice [Kramers]

`In my work so far` is again the author's own experience.

```markdown
### A Quick Intermezzo on Delta Functions and Integration by Parts

In my work so far, I got the feeling that two mathematical tricks provide the most joy to physicists when they don't know how to proceed: 1) Taylor Expansions and 2) Integration by Parts.
We already encountered the Taylor expansion, so get ready to observe the second trick, integration by parts (IbP).

It should be first stated that the delta is a weird beast which is more or less only defined where it's argument is zero.
```

The detour closes with `Intermezzo is over.`

## 9. Voice versus slips

Keep the candour and looseness; get the language and math right.

| Slip in the posts | Write instead |
|---|---|
| `To get it core idea out of the way` [Doob], `At it's core` [Doob] | its |
| `suceed` [FlowMatching], `loosing` [BlackScholes] | succeed, losing |
| `SDE's` as a plural [TheEhrenfestProcess] | SDEs |
| `you final gold coin score` [FeynmanKac] | your |
| `we're really want to` [TheAdjointMethod] | we really want to |
| `respectively we don't even know` [TheAdjointMethod] | or rather |
| `derive with respect to the time` [DiffusionLikelihoods] | differentiate |
| `nominator` [TheEhrenfestProcess] | numerator |
| `If this equation wouldn't hold` [DiscreteDiffusion] | If this equation didn't hold |
| `on first sight` [DiffusionLikelihoods] | at first sight |
| `seldomly` [RSA], `Consequentially` [TheAdjointMethod] | seldom, consequently |
| `It turns out, that` [Sinkhorn] | It turns out that |

The posts also contain dropped or doubled words, comma splices, draft comments, placeholder alt text (`Description of the image`) and math slips (missing `dt` or factors, swapped symbols, wrong numbers). Proofread, write real alt text, and check every sign, factor, limit and number yourself.

Take no voice cues from smooth, summary-closing blocks, which read as textbook or chatbot text (a judgement from register): parts of AISSMC, the opening of ContTimeMarkovChain, the option definitions in BlackScholes. Nor from "See also" link sentences, added in May 2026 by AI-co-authored commits. Joke-free stretches are normal here (Reparam, HMC).

## 10. Self-check

The draft is done when all hold.

1. The opening follows section 3 and goes to work without a roadmap.
2. No restatements pile up after the last result.
3. Each sentence sits on its own source line.
4. This prints nothing: `grep -niE '—|in summary|in conclusion|^#+ *(conclusion|summary|references)|^(moreover|hence)\b|in plain words|believe it or not|too (good|cheap) to be true|all along|the only catch|ceremony' <post>`
5. A reader can follow each derivation line to line, one move at a time, and every object in the recipe is linked to the one in the proof.
6. Every display sits inside a sentence, and each key one is restated in plain words.
7. At least one step is opened by the reader's question and answered on the next line.
8. Count the quips and asides: they are within the budget of section 2, each new for this post, none a polished punchline.
9. Every anecdote, opinion, measurement and claim of personal experience came from the human or from something you ran.
10. At most one of title and excerpt jokes.
11. `bundle exec jekyll build -d <dir>` succeeds, and no math on the built page has turned into a `<table>` or `<em>`.
12. Spelling, German-influenced constructions and all math have had their own pass.
13. Read a paragraph of the draft beside one from the three posts above. Where the draft sounds more formal, smoother or more summarising, rewrite it.
