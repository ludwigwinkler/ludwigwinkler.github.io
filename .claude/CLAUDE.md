# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

A Jekyll site: blog posts on ML and math, interactive explainers, photography and notes on kleptocracy.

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

- Front matter: `layout: post`, `title`, `category: blog`, `date`, `excerpt`, optional `image` (listing thumbnail).
- The layout does not load MathJax: put `{% include mathjax3.html %}` right after the front matter.
- Wrap wide equations in `<div style="overflow-x: auto; overflow-y: hidden;">`.
- Derivations are detailed and stepwise, with physical intuition. Code examples use PyTorch. Section headings are `###`.

### Interactive widgets

All widgets of one post live in `blogposts/_posts/html/<post-filename>.html`, one `{% if include.widget == "name" %}` branch each (style, markup, script). The post embeds them with:

```liquid
{% include_relative html/<post-filename>.html widget="name" %}
```

- Give that file no front matter. `_config.yml` sets `published: false` for its folder so it is not rendered as a post.
- Posts load no site JavaScript (the jQuery include in `_layouts/post.html` is commented out), so write self-contained vanilla JS.
- Shared CSS may be emitted only by the first widget (as in `BasicsWithMatrics`); check before reordering or removing it.
