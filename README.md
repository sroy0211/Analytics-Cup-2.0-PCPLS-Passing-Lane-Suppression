# PC-PLS: Crediting Defenders for the Passes That Never Happen

**Analytics Cup 2.0 · Defensive Positioning · SkillCorner A-League 2024/25 open data**

**Video (3 min):** [youtu.be/ZnTFzI6XNnQ](https://youtu.be/ZnTFzI6XNnQ) · **Live dashboard:** [pcpls-passing-lane-suppression.streamlit.app](https://pcpls-passing-lane-suppression.streamlit.app/) · **Reproduce in your browser:** [Open in Colab](https://colab.research.google.com/github/sroy0211/Analytics-Cup-2.0-PCPLS-Passing-Lane-Suppression/blob/main/notebooks/PC_PLS_Analytics_Cup.ipynb)

## The idea

Defensive stats count what a defender *does*: tackles, interceptions, blocks. But good positioning often looks like nothing: the passer looks up, the dangerous pass is closed, and it is never played. No stat sheet records it.

PC-PLS (Passing-lane suppression) measures it. Half a second before every pass, it draws a lane from the ball to each team-mate the passer could pick. It scores how blocked each lane is, from 0% (wide open) to 100% (defenders fully in the way). Then it asks two questions. Does blocking change what attackers do? If so, how much threat does it remove, and which defenders earned it?

## How it works

1. **Lanes.** SkillCorner's dynamic events list the passing options at each moment. For each option I draw a corridor from the ball to the receiver, using tracking data 0.5 s before the pass.
2. **Blocking score.** Each defender is a 1.3 m disk. A defender on the lane closes it fully, and one just beside it closes it partly. The score adds these up and is capped at 100%.
3. **Effect on choices.** A choice model compares the options *within the same decision*. Pass length, direction, threat and marking are held equal.
4. **Threat removed.** For each lane, threat removed = (chance the pass is picked and completed if the lane were open − the actual chance) × the lane's xT. xT, or expected threat, is SkillCorner's estimate of how much a completed pass raises the chance of scoring. The threat removed is shared between the defenders by how much each one blocked.
5. **Player ratings.** Ratings are per 90 minutes. Players with few minutes are pulled toward their position's average, and every rating has a 90% likely range.

The method was built on one match, kept out of the tests. The three tests and pass marks were written down before running them on the other 19.

## What I found

The 20 matches give 39,625 passing lanes across 8,757 passing decisions.

**1. Attackers avoid blocked lanes.** In a three-option decision, an open option is picked 33% of the time. A typically blocked lane (52%) is picked 27% of the time, and a fully blocked lane 23%. This still holds when SkillCorner's own pass-completion estimate is added, so blocking adds information that model doesn't capture.

**2. Blocked passes fail more.** A pass played into a blocked lane is lost 13.0% of the time, against 5.5% for an open lane.

**3. It is a repeatable skill.** A player's rating in one half of his minutes matches the other half with 0.84 consistency (pass mark 0.5). It is 0.83 across different matches and 0.67 within the same position.

**4. It reduces shots.** Possessions in which the most dangerous options were blocked end in a shot less often.

About half of the threat removed comes from passes that were never played: exactly what existing defensive stats miss.

![Match moment](docs/match_moment.png)

*Figure 1. Brisbane FC 0–1 Perth Glory, 21 Dec 2024, 30'. Jelacic plays the open pass to Zimarino. The more dangerous lane to Waddingham is 97% blocked, mainly by Pennington, and is picked 19% of the time instead of 29% if open. Pennington earns about 70% of the 0.015 xT removed.*

![Top 15 lane blockers](docs/scouting_top15.png)

*Figure 2. The top 15 of 92 qualified players (≥180 minutes, ≥30 contested lanes); dot = rating, bar = likely range. Rufer (Wellington Phoenix) leads with 0.113 xT removed per 90. Bility (Brisbane) is the top centre-back.*

## Robustness

- Same direction with snapshots at 0.3 s, 0.5 s and 1.0 s before the pass (strongest closest to it), under all 9 lane-width settings, and on the design match.
- Blocking agrees with SkillCorner's labels: harder passes, more pressure, less time on the ball.
- Off-camera players affect only 3% of credit; adding 3D body orientation (two matches) did not improve the model.

## Who it is for

The Streamlit dashboard lets **scouts** rank defenders on positioning with honest ranges, **coaches** replay any moment to see which lanes were closed and by whom, and **players** see what off-ball positioning is worth.

## Limitations

- SkillCorner defines the option set; unlisted lanes are not scored.
- Match data, not an experiment: a within-decision association removes much of the context, not all of it.
- Most players have 1–3 matches, hence adjusted ratings with ranges.
- Positions only, no speed or movement direction.
- Defenders who read a pass and step toward it hide part of the effect, so results are likely an underestimate.

## Reproduce it

Only SkillCorner open data is used, downloaded at run time (pinned to commit `4340d27`). The live dashboard reads the verified outputs on the `dashboard-data` branch.

**Colab (no install):** open the link at the top and click Runtime → Run all. In about 10 minutes it runs the tests, the pipeline and a check against the published numbers, then prints a dashboard link.

**Local (Python 3.11+):**

```bash
git clone https://github.com/sroy0211/Analytics-Cup-2.0-PCPLS-Passing-Lane-Suppression.git
cd Analytics-Cup-2.0-PCPLS-Passing-Lane-Suppression
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -v                                   # 4 tests
python scripts/run_pipeline.py --skip-pose  # ~7 min incl. download
python scripts/check_parity.py              # expect OVERALL: PASS
streamlit run app/app.py                    # dashboard
```

Outputs go to `./analytics_cup/`; set `PCPLS_BASE_DIR` to change this. Leave out `--skip-pose` to add the optional body-pose check, which downloads about 1.3 GB. The `pcpls/` package works on any match in SkillCorner's tracking and dynamic-events format, so clubs can run it on their own data.

## Credits and licence

Data: [SkillCorner open data](https://github.com/SkillCorner/opendata) (MIT licence). `main` holds code only; the `dashboard-data` branch holds the derived outputs and match info, with SkillCorner's licence. Code: MIT licence (`LICENSE.md`). Author: Souvik Roy.
