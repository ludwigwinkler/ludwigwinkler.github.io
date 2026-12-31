# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

A static Jekyll site with no backend: blog posts on ML, math and statistical mechanics, interactive explainers, photography and notes on kleptocracy.

## Commands

```bash
bundle install                    # gems go to vendor/cache (.bundle/config)
bundle exec jekyll serve          # preview at http://127.0.0.1:4000/
bundle exec jekyll build -d DIR   # build check into DIR instead of _site/
```

There are no tests or linter: verify a change by building and opening the affected page. "Excerpt modified" warnings from `blogposts/_posts/html/` and the pagination deprecation are expected.

## Deployment

GitHub Pages' legacy builder publishes the root of `master`. It runs Jekyll 3.10 with Pages' own plugin set, not the Jekyll 4.3 in `Gemfile.lock` (checked 2026-12), so a passing local build does not prove the published one. Avoid Jekyll 4-only features and custom plugins.

Keep agent docs under `.claude/`: Pages can publish Markdown from elsewhere in the repo.

## Architecture

A file's directory decides where it is listed; `_config.yml` `defaults` assign layouts and permalinks.

**Blog:** `blogposts/_posts/YYYY-MM-DD-Name.md` is served at `/blog/Name/`. `_layouts/blog.html` lists `site.categories.blogposts`, a category that comes from the directory name, not from the `category: blog` front matter. Post images live under `blog/<Topic>/`.

**Explainers** are pages, not posts: `explainers/<section>/<slug>/` holds `index.md` (metadata) and `content.html` (standalone document). See `explainers/_README.md` for the format.

- `_layouts/explainers.html` only renders `section:` values `Physics`, `Math`, `Bio` and `Programming`; any other value drops the card silently.
- Leave `content.html` without front matter, or it becomes a listed page of its own.
- `_layouts/explainer.html` loads it in an iframe that grows to the content height. It needs its own CSS, JS and MathJax, and should not size itself from the viewport (`vh`).

**Photography:** `photography/_posts/` posts call `{% include image-gallery.html folder="photo_gallery/<trip>" %}`. The include matches every image whose path *contains* that string.

**Kleptocracy:** `globalizedfinance/_posts/`.

**Styling:** pages load the committed `assets/css/main.css`. The files in `assets/sass/` are not compiled by the build.

## Writing blog posts

Before drafting or rewriting a post, read both style guides for the author's voice:

- `.claude/writing-style.md`: the primary guide.
- `.claude/writing-style-neon.md`: a second analysis of the same posts, which adds a length guide, the assumed reader and more German-influenced slips to avoid.

Where the guides disagree, follow `writing-style.md`. The rules in this file win over both, including the precedence note at the top of `writing-style-neon.md`.

- Front matter: `layout: post`, `title`, `category: blog`, `date`, `excerpt`, optional `image` (listing thumbnail).
- The layout does not load MathJax: put `{% include mathjax3.html %}` right after the front matter.
- Derivations are detailed and stepwise, often with physical intuition. Section headings are `###`.
- Code examples use `torch`, for instance for softmax and logsumexp. Explain and demonstrate numerical stability tricks, such as subtracting the max in logsumexp.
- Images and other assets are referenced from `/blog/` or `/assets/`.
- Keep wide equations and code scrollable:

```markdown
<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
S[p] = \mathbb{E}_{p(x)} [ - \ln p(x)]
\end{align*}
$$
</div>
```

### Interactive widgets

Keep article prose in Markdown and post-specific HTML, CSS and JavaScript in `blogposts/_posts/html/<post-basename>.html`, with the same basename as the post, date included. Embed it with:

```liquid
{% include_relative html/<post-basename>.html %}
```

For several fragments, give each its own `{% if include.widget == "name" %}` branch in that file and pass `widget="name"` to the include.

- Scope widget styles and script selectors to the widget's container.
- Reuse the post's MathJax include.
- Give that file no front matter. `_config.yml` sets `published: false` for its folder so it is not rendered as a post.
- Posts load no site JavaScript (the jQuery include in `_layouts/post.html` is commented out), so write self-contained vanilla JS.
- Shared CSS may be emitted only by the first widget (as in `BasicsWithMatrics`); check before reordering or removing it.

## Editing

- Make concise edits that fit their context, preserving MathJax formatting and code block styles.
- When showing an edit in a reply, mark unchanged parts with `// ...existing code...` instead of repeating them. Never write that placeholder into a file.
- Create new files inside the current checkout: in a worktree, that is the worktree, not the main checkout.

# Copilot Instructions for ludwigwinkler.github.io

## Project Overview
This is a Jekyll-based static site, primarily for technical blogging and documentation. Posts are written in Markdown and reside in `blogposts/_posts/`. The site uses MathJax for rendering mathematical notation and often includes code snippets (Python, Torch, etc.) for machine learning and statistical mechanics topics.

## Key Directories & Files
- `blogposts/_posts/`: Main content, Markdown blog posts with embedded math/code
- `.github/copilot-instructions.md`: This file, for agent guidance
- `_layouts/`, `_includes/`: Jekyll HTML templates and partials
- `assets/`, `images/`: Static resources

## Authoring & Editing Patterns
- Posts use extended Markdown, with MathJax blocks for equations and `<div style="overflow-x: auto;">` for wide math/code
- Python code is often shown for ML examples; use `torch` for softmax/logsumexp demos
- When editing Markdown, preserve MathJax formatting and code block styles
- Keep article prose in Markdown and post-specific HTML/CSS/JavaScript in `blogposts/_posts/html/<post-basename>.html`, using the same basename (including the date) as the post.
- Insert HTML fragments with `{% include_relative html/<post-basename>.html %}`. When a post has multiple fragments, select conditional blocks in that file with an `include_relative` parameter such as `widget="name"`. Scope widget styles and script selectors to their container and reuse the post's MathJax include.
- Use line comments `// ...existing code...` when editing files to avoid repeating unchanged content
- For new files, place them inside `/Users/ludwigwinkler/Work/ludwigwinkler.github.io`

## Conventions
- Mathematical derivations are detailed and stepwise, often with physical intuition
- Posts may include inline explanations, code, and visualizations
- Numerical stability tricks (e.g., subtracting max in logsumexp) are explained and demonstrated
- Use clear section headers (`###`) and keep math blocks scrollable for readability

## Build & Preview
- Standard Jekyll workflow: `bundle exec jekyll serve` to build/preview locally
- MathJax is loaded via CDN in post headers for math rendering

## Integration Points
- No backend/server code; all content is static
- MathJax for math, Torch for ML code snippets
- Posts may reference external images/assets in `/blog/` or `/assets/`

## Example: Editing a Post
When updating a post, insert new content using:
```markdown
// ...existing code...
New content here
// ...existing code...
```
This keeps diffs minimal and readable for agents and humans.

## Example: Adding a MathJax Block
```markdown
<div style="overflow-x: auto;">
$$
\begin{align*}
S[p] = \mathbb{E_{p(x)}} [ - \ln p(x)]
\end{align*}
$$
</div>
```

## Agent Workflow
- Always use concise, context-aware edits
- Avoid repeating unchanged code
- Place new files in the main project directory
- Use project-specific math/code conventions

---

If any section is unclear or missing, please provide feedback to improve these instructions.