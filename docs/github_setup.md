# Publishing FarmRisk.AI to GitHub + working version-by-version

The repository is already prepared: `README.md`, `LICENSE` (MIT), `.gitignore`,
`CHANGELOG.md`, and a Git repo initialized on branch `main` with your name/email
configured. You just need to make the first commit and push — in **your own Mac
Terminal** (Git needs to manage lock files, which the assistant's sandbox can't).

## 1. Open Terminal at the project

```bash
cd ~/Documents/Claude/Projects/FarmRisk.AI
```

(Open the Terminal app, paste that, press Enter.)

## 2. First commit + version tag

```bash
rm -f .git/index.lock                 # clears a leftover lock from setup
git add -A
git commit -m "v0.1.0: FarmRisk.AI risk engine, pipeline, API, UI"
git tag -a v0.1.0 -m "First tagged prototype"
```

## 3. Create the GitHub repo and push

1. Go to https://github.com/new
2. Repository name: `FarmRisk.AI` · choose **Public** (portfolio) or **Private**.
3. **Do not** add a README, license, or .gitignore there — you already have them.
4. Click *Create repository*, then run (replace `USERNAME`):

```bash
git remote add origin https://github.com/USERNAME/FarmRisk.AI.git
git branch -M main
git push -u origin main --tags
```

Git will ask you to authenticate the first time. Easiest option: install the
GitHub CLI (`brew install gh`, then `gh auth login`) — it handles login for you.

Your code and the `v0.1.0` tag are now on GitHub.

## 4. Working version-by-version (the everyday loop)

You'll use [semantic versioning](https://semver.org): `MAJOR.MINOR.PATCH`.
- **PATCH** (`0.1.1`) — small fixes.
- **MINOR** (`0.2.0`) — new features, nothing broken.
- **MAJOR** (`1.0.0`) — big or breaking changes.

For each new piece of work:

```bash
# 1. Start a branch for the change
git checkout -b feature/real-weather-calibration

# 2. ...make your edits, then run the tests...
PYTHONPATH=. pytest tests/

# 3. Commit in small, clear steps
git add -A
git commit -m "Calibrate index on real Open-Meteo weather"

# 4. Push the branch
git push -u origin feature/real-weather-calibration
```

On GitHub, open a **Pull Request** to merge the branch into `main`. When it's
merged and you're ready to cut a version:

```bash
git checkout main && git pull
# add a dated section to CHANGELOG.md describing what changed, commit it, then:
git tag -a v0.2.0 -m "Real-weather calibration"
git push origin main --tags
```

Optionally turn the tag into a **GitHub Release** (Releases → Draft a new
release → pick the tag → paste the changelog notes). That gives you a clean,
public version history — exactly the kind of thing that reads well on a resume.

## 5. Good habits

- **Never commit secrets.** API keys, `.env`, and `.cdsapirc` are already
  git-ignored. Keep credentials in environment variables, not in code.
- **Databases aren't committed** (`*.db` is ignored) — they're rebuilt from
  source with the initializer. That keeps the repo small and reproducible.
- **Write the changelog as you go**, one line per change under `[Unreleased]`.
- **Commit small and often** with clear messages; it makes your history readable.

## Commit message style (simple)

```
Short summary in the imperative ("Add X", "Fix Y")

Optional longer explanation of what and why, if the summary isn't enough.
```
