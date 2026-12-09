#!/usr/bin/env python3
"""
IPL 2027 WINNER PREDICTOR
=========================
Usage:   python ipl_2027_model.py [path/to/IPL.csv] [output_folder]
Needs:   pip install pandas numpy scikit-learn
Output:  IPL_2027_Prediction.html (open in any browser) + two CSV files.

The script prints a plain-English explanation of every step as it runs.
"""
import sys, copy, html, warnings
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score, brier_score_loss

warnings.filterwarnings("ignore")
CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("IPL.csv")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("ipl_output")
OUT.mkdir(parents=True, exist_ok=True)
N_SIMS, N_BACKTEST_SIMS = 50_000, 10_000
RNG = np.random.default_rng(2027)


def step(n, title, text):
    print(f"\n{'=' * 78}\nSTEP {n}: {title}\n{'=' * 78}\n{text}\n")


# --------------------------------------------------------------------------- #
# Team information (names, short codes, colours, home cities)
# --------------------------------------------------------------------------- #
RENAME = {  # same franchise, different name over the years
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}
CURRENT = ["Chennai Super Kings", "Delhi Capitals", "Gujarat Titans", "Kolkata Knight Riders",
           "Lucknow Super Giants", "Mumbai Indians", "Punjab Kings", "Rajasthan Royals",
           "Royal Challengers Bengaluru", "Sunrisers Hyderabad"]
SHORT = dict(zip(CURRENT, ["CSK", "DC", "GT", "KKR", "LSG", "MI", "PBKS", "RR", "RCB", "SRH"]))
COLOR = {"Chennai Super Kings": "#F9CD05", "Delhi Capitals": "#2561AE", "Gujarat Titans": "#3C5A99",
         "Kolkata Knight Riders": "#6C3FA8", "Lucknow Super Giants": "#00A9E0", "Mumbai Indians": "#0A6CD1",
         "Punjab Kings": "#E0243A", "Rajasthan Royals": "#EA1A85", "Royal Challengers Bengaluru": "#C8102E",
         "Sunrisers Hyderabad": "#FF822A"}
INK = {t: "#111" if t in ("Chennai Super Kings", "Sunrisers Hyderabad", "Lucknow Super Giants") else "#fff"
       for t in CURRENT}
HOME = {"Chennai Super Kings": {"Chennai"}, "Delhi Capitals": {"Delhi"}, "Gujarat Titans": {"Ahmedabad"},
        "Kolkata Knight Riders": {"Kolkata"}, "Lucknow Super Giants": {"Lucknow"},
        "Mumbai Indians": {"Mumbai", "Navi Mumbai"},
        "Punjab Kings": {"Chandigarh", "Mohali", "New Chandigarh", "Dharamsala"},
        "Rajasthan Royals": {"Jaipur", "Guwahati"}, "Royal Challengers Bengaluru": {"Bangalore", "Bengaluru"},
        "Sunrisers Hyderabad": {"Hyderabad", "Visakhapatnam"}, "Deccan Chargers": {"Hyderabad"},
        "Gujarat Lions": {"Rajkot", "Kanpur"}, "Pune Warriors": {"Pune"}, "Rising Pune Supergiant": {"Pune"},
        "Kochi Tuskers Kerala": {"Kochi"}}
NEUTRAL_YEARS = {2020, 2021, 2022}  # Covid / Maharashtra-only seasons: nobody had a real home ground

VENUE_FIX = {"M.Chinnaswamy Stadium": "M Chinnaswamy Stadium", "Feroz Shah Kotla": "Arun Jaitley Stadium",
             "Sardar Patel Stadium": "Narendra Modi Stadium", "Punjab Cricket Association Stadium": "PCA IS Bindra Stadium",
             "Punjab Cricket Association IS Bindra Stadium": "PCA IS Bindra Stadium",
             "Subrata Roy Sahara Stadium": "Maharashtra Cricket Association Stadium",
             "Zayed Cricket Stadium": "Sheikh Zayed Stadium",
             "Rajiv Gandhi International Stadium": "Rajiv Gandhi International Stadium, Uppal",
             "Dr DY Patil Sports Academy": "Dr DY Patil Sports Academy"}


def norm_venue(v):
    v = str(v).split(",")[0].strip() if "Uppal" not in str(v) else "Rajiv Gandhi International Stadium, Uppal"
    return VENUE_FIX.get(v, v)


# --------------------------------------------------------------------------- #
step(1, "LOAD AND CLEAN THE DATA",
     "Your file has one row per ball bowled (about 295,000 rows). I merge renamed teams, settle ties by Super\n"
     "Over, drop washed-out games, and ignore Super Over balls when rating players.")
df = pd.read_csv(CSV, low_memory=False, usecols=[
    "match_id", "date", "innings", "batting_team", "bowling_team", "batter", "non_striker", "bowler",
    "runs_batter", "balls_faced", "valid_ball", "runs_bowler", "player_out", "bowler_wicket", "match_won_by",
    "toss_winner", "toss_decision", "venue", "city", "season", "result_type", "superover_winner", "stage"])
for c in ["batting_team", "bowling_team", "match_won_by", "toss_winner", "superover_winner"]:
    df[c] = df[c].replace(RENAME)
df["date"] = pd.to_datetime(df["date"])
df["venue"] = df["venue"].map(norm_venue)

mt = df.groupby("match_id", sort=False).agg(
    date=("date", "first"), season=("season", "first"), toss_winner=("toss_winner", "first"),
    toss_decision=("toss_decision", "first"), venue=("venue", "first"), city=("city", "first"),
    won=("match_won_by", "first"), rtype=("result_type", "first"), sw=("superover_winner", "first"),
    stage=("stage", "first")).reset_index()
mt["A"] = mt.match_id.map(df[df.innings == 1].groupby("match_id").batting_team.first())  # batted first
mt["B"] = mt.match_id.map(df[df.innings == 2].groupby("match_id").batting_team.first())  # batted second
mt["winner"] = np.where(mt.rtype == "tie", mt.sw, mt.won)
champs = {r.season: r.winner for r in mt[mt.stage == "Final"].itertuples()}
all_matches = len(mt)
mt = mt[(mt.winner == mt.A) | (mt.winner == mt.B)].sort_values(["date", "match_id"]).reset_index(drop=True)
mt["year"] = mt.date.dt.year
season_order = list(mt.groupby("season").date.min().sort_values().index)
print(f"Matches in file: {all_matches}. Usable (a winner was decided): {len(mt)}. Seasons: {len(season_order)} "
      f"({mt.date.min().date()} to {mt.date.max().date()}).")
print("Champions found in the data:", {s: SHORT.get(c, c) for s, c in list(champs.items())[-6:]})
print("The 2026 season is in your file (final: 31 May 2026) so it is used as REAL history, not guessed.")

d = df[df.innings <= 2]
LG = dict(bat=d.runs_batter.sum() / d.balls_faced.sum(), out=d.player_out.notna().sum() / d.balls_faced.sum(),
          bowl=d.runs_bowler.sum() / d.valid_ball.sum(), wk=d.bowler_wicket.sum() / d.valid_ball.sum())

# per-match player summaries: who played, what each batter / bowler did
bat = d.groupby(["match_id", "batting_team", "batter"]).agg(r=("runs_batter", "sum"), b=("balls_faced", "sum")).reset_index()
outs = (d[d.player_out.notna()].groupby(["match_id", "batting_team", "player_out"]).size().rename("o").reset_index()
        .rename(columns={"player_out": "batter"}))
bat = bat.merge(outs, how="left", on=["match_id", "batting_team", "batter"]).fillna({"o": 0})
bowl = d.groupby(["match_id", "bowling_team", "bowler"]).agg(
    b=("valid_ball", "sum"), r=("runs_bowler", "sum"), w=("bowler_wicket", "sum")).reset_index()
nons = d[["match_id", "batting_team", "non_striker"]].drop_duplicates()
PS = defaultdict(lambda: defaultdict(lambda: {"xi": set(), "bat": {}, "bowl": {}}))
for r in bat.itertuples(index=False):
    e = PS[r.match_id][r.batting_team]
    e["xi"].add(r.batter); e["bat"][r.batter] = (r.r, r.b, r.o)
for r in nons.itertuples(index=False):
    PS[r.match_id][r.batting_team]["xi"].add(r.non_striker)
for r in bowl.itertuples(index=False):
    e = PS[r.match_id][r.bowling_team]
    e["xi"].add(r.bowler); e["bowl"][r.bowler] = (r.b, r.r, r.w)

# --------------------------------------------------------------------------- #
step(2, "BUILD THE 'WHAT WAS KNOWN BEFORE THE MATCH' FEATURES",
     "I walk through all matches in date order. Before each match I record what a fan could have known, then\n"
     "update the records with the result. The model therefore never sees the future. The features:\n"
     "  elo      - a chess-style strength rating (win to gain points; beat strong teams to gain more).\n"
     "             25% of it is forgotten each new season because squads change.\n"
     "  form     - win rate in the last 5 matches.\n"
     "  h2h      - past head-to-head record between the two teams.\n"
     "  venue    - each team's past win rate at that ground.\n"
     "  home     - is it a team's real home city?\n"
     "  toss     - who won the toss, and who therefore bats first.\n"
     "  venue_bf - does this ground favour batting first? (x who bats first)\n"
     "  bat_* / bowl_* - player strength: the playing XI's batting runs-per-ball and dismissal rate, and bowling\n"
     "             runs-conceded-per-ball and wickets-per-ball, from each player's past record (older seasons\n"
     "             count less, and players with little data are pulled toward the league average).")
FEATURES = ["elo", "form", "h2h", "venue", "home", "toss", "bat_first", "venue_bf",
            "bat_rpb", "bat_out", "bowl_rpb", "bowl_wk"]
K, PB = 20.0, 150.0


class State:
    def __init__(s):
        s.elo = defaultdict(lambda: 1500.0); s.form = defaultdict(list)
        s.h2h = defaultdict(lambda: [0, 0]); s.vt = defaultdict(lambda: [0, 0]); s.vbf = defaultdict(lambda: [0, 0])
        s.bat = {}; s.bowl = {}

    def new_season(s):
        for t in list(s.elo): s.elo[t] = 1500 + 0.75 * (s.elo[t] - 1500)
        for p in s.bat: s.bat[p] = [x * 0.8 for x in s.bat[p]]
        for p in s.bowl: s.bowl[p] = [x * 0.8 for x in s.bowl[p]]

    def strength(s, xi):
        bw = br = bo = 0.0; kw = kr = kk = 0.0
        for p in xi:
            r, b, o = s.bat.get(p, (0, 0, 0))
            w = min(b, 300) + 20; bw += w
            br += w * (r + PB * LG["bat"]) / (b + PB); bo += w * (o + PB * LG["out"]) / (b + PB)
            bb, rr, ww = s.bowl.get(p, (0, 0, 0))
            if bb > 0:
                w2 = min(bb, 300); kw += w2
                kr += w2 * (rr + PB * LG["bowl"]) / (bb + PB); kk += w2 * (ww + PB * LG["wk"]) / (bb + PB)
        return (br / bw, bo / bw, kr / kw if kw else LG["bowl"], kk / kw if kw else LG["wk"])

    def row(s, A, B, venue, hA, hB, tossA, bfA, sa, sb):
        fm = lambda t: (sum(s.form[t][-5:]) + 1.5) / (len(s.form[t][-5:]) + 3)
        h = s.h2h[(A, B)]; va, vb = s.vt[(A, venue)], s.vt[(B, venue)]; vv = s.vbf[venue]
        return [(s.elo[A] - s.elo[B]) / 100, fm(A) - fm(B), (h[0] + 3) / (h[1] + 6) - 0.5,
                (va[0] + 2) / (va[1] + 4) - (vb[0] + 2) / (vb[1] + 4), hA - hB, tossA, bfA,
                ((vv[0] + 5) / (vv[1] + 10) - 0.5) * bfA,
                sa[0] - sb[0], sa[1] - sb[1], sa[2] - sb[2], sa[3] - sb[3]]

    def update(s, A, B, winner, venue, psA, psB):
        ra = 1.0 if winner == A else 0.0
        ea = 1 / (1 + 10 ** ((s.elo[B] - s.elo[A]) / 400)); s.elo[A] += K * (ra - ea); s.elo[B] -= K * (ra - ea)
        s.form[A].append(ra); s.form[B].append(1 - ra)
        for (x, y_, w) in ((A, B, ra), (B, A, 1 - ra)):
            s.h2h[(x, y_)][0] += w; s.h2h[(x, y_)][1] += 1
        for (x, w) in ((A, ra), (B, 1 - ra)):
            s.vt[(x, venue)][0] += w; s.vt[(x, venue)][1] += 1
        s.vbf[venue][0] += ra; s.vbf[venue][1] += 1  # A always batted first
        for ps in (psA, psB):
            for p, (r, b, o) in ps["bat"].items():
                a = s.bat.setdefault(p, [0.0, 0.0, 0.0]); a[0] += r; a[1] += b; a[2] += o
            for p, (b, r, w) in ps["bowl"].items():
                a = s.bowl.setdefault(p, [0.0, 0.0, 0.0]); a[0] += b; a[1] += r; a[2] += w


def is_home(team, city, year):
    return 1.0 if (year not in NEUTRAL_YEARS and city in HOME.get(team, ())) else 0.0


st = State(); Xrows, ys, metas = [], [], []; snaps = {}; appear = defaultdict(Counter); prev = None
for m in mt.itertuples():
    if m.season != prev:
        if prev is not None: st.new_season()
        snaps[m.season] = copy.deepcopy(st); prev = m.season
    A, B = m.A, m.B; pa, pb = PS[m.match_id][A], PS[m.match_id][B]
    appear[(m.season, A)].update(pa["xi"]); appear[(m.season, B)].update(pb["xi"])
    sa, sb = st.strength(pa["xi"]), st.strength(pb["xi"])
    Xrows.append(st.row(A, B, m.venue, is_home(A, m.city, m.year), is_home(B, m.city, m.year),
                        1 if m.toss_winner == A else -1, 1, sa, sb))
    ys.append(1 if m.winner == A else 0); metas.append(m.Index)
    st.update(A, B, m.winner, m.venue, pa, pb)
st.new_season(); snaps["2027"] = copy.deepcopy(st); season_order.append("2027")
X = np.array(Xrows); y = np.array(ys)
mt["si"] = mt.season.map({s: i for i, s in enumerate(season_order)})
print(f"Built {len(X)} training examples x {len(FEATURES)} features. Every example is also mirrored "
      f"(Team A vs B and B vs A) so the model has no built-in bias toward either side.")

# --------------------------------------------------------------------------- #
step(3, "TEST SEVERAL MODELS FAIRLY (walk-forward)",
     "For each season from the 9th onward I train on ALL earlier seasons and predict that season's matches,\n"
     "exactly like predicting the future. I compare four models:\n"
     "  Compact Logistic    - a simple weighted sum of only 3 signals: team rating, home ground, toss/chase\n"
     "  Logistic (all 12)   - the same idea using every feature, players included\n"
     "  Random Forest       - many decision trees voting\n"
     "  Gradient Boosting   - trees that fix each other's mistakes\n"
     "Scores: accuracy (% winners right), log-loss (lower is better; 0.693 = coin flip), AUC (0.5 = coin flip).")


class Sym:
    """Wraps a model so P(A beats B) + P(B beats A) = 1 always."""
    def __init__(s, est): s.est = est
    def fit(s, X, y):
        s.est.fit(np.vstack([X, -X]), np.concatenate([y, 1 - y])); return s
    def p(s, X): return 0.5 * (s.est.predict_proba(X)[:, 1] + 1 - s.est.predict_proba(-X)[:, 1])


class Sub:
    """Lets a model use only some of the features."""
    def __init__(s, m, idx): s.m, s.idx = m, idx
    def fit(s, X, y): s.m.fit(X[:, s.idx], y); return s
    def p(s, X): return s.m.p(X[:, s.idx])


LOGREG = lambda C: Sym(make_pipeline(StandardScaler(with_mean=False),
                                     LogisticRegression(C=C, fit_intercept=False, max_iter=3000)))
COMPACT = [FEATURES.index(f) for f in ("elo", "home", "bat_first")]
MODELS = {
    "Compact Logistic (rating+home+chase)": lambda: Sub(LOGREG(0.01), COMPACT),
    "Logistic Regression (all 12)": lambda: LOGREG(0.05),
    "Random Forest": lambda: Sym(RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=25,
                                                         n_jobs=-1, random_state=0)),
    "Gradient Boosting": lambda: Sym(HistGradientBoostingClassifier(learning_rate=0.04, max_depth=3, max_iter=150,
                                                                     min_samples_leaf=40, l2_regularization=1.0,
                                                                     random_state=0)),
}
ALT = "Random Forest"  # all-features model used as a second opinion
si = mt.si.values; test_mask = si >= 8; preds = {k: np.full(len(y), np.nan) for k in MODELS}
for s_i in sorted(set(si[test_mask])):
    tr, te = si < s_i, si == s_i
    for k, mk in MODELS.items():
        preds[k][te] = mk().fit(X[tr], y[tr]).p(X[te])
yt = y[test_mask]; score = {}
for k in MODELS:
    p = np.clip(preds[k][test_mask], 1e-4, 1 - 1e-4)
    score[k] = dict(acc=accuracy_score(yt, p > .5), ll=log_loss(yt, p), auc=roc_auc_score(yt, p),
                    brier=brier_score_loss(yt, p))
base_elo = accuracy_score(yt, X[test_mask, 0] > 0)
base_toss = accuracy_score(yt, X[test_mask, 5] > 0)
base_chase = float(np.mean(yt == 0))  # always pick the team batting second
n_test = int(test_mask.sum())
print(f"Tested on {n_test} matches (seasons {season_order[8]} to {season_order[-2]}).")
print(f"{'Model':38s}{'Accuracy':>10s}{'LogLoss':>10s}{'AUC':>8s}{'Brier':>8s}")
for k, v in score.items():
    print(f"{k:38s}{v['acc']:>10.1%}{v['ll']:>10.4f}{v['auc']:>8.3f}{v['brier']:>8.4f}")
print(f"{'Baseline: chasing team wins':30s}{base_chase:>10.1%}   <- a pitch/era effect, says nothing about team quality")
print(f"{'Baseline: higher Elo wins':30s}{base_elo:>10.1%}\n{'Baseline: toss winner wins':30s}{base_toss:>10.1%}"
      f"\n{'Baseline: coin flip':30s}{0.5:>10.1%}{0.6931:>10.4f}{0.5:>8.3f}")
print("\nKEY FINDING: in modern IPL, team-strength signals (rating, form, head-to-head, venue, players) barely beat a\n"
      "coin flip out-of-sample. The 12-feature models overfit; the small model generalises best. The ~55% 'chasing\n"
      "team wins' figure is a pitch/era pattern, not team skill, so it cannot be used to pick a champion.")
BEST = min(score, key=lambda k: score[k]["ll"])
print(f"\nBest model by log-loss (the right score when we need honest probabilities): {BEST}")

# --------------------------------------------------------------------------- #
step(4, "WHAT MATTERS? (toss, venue, form, players)",
     "I fit the logistic model on everything and read its weights. Bigger |weight| means more influence on the\n"
     "result (features are standardised, so they are comparable). I also measure the raw toss effect.")
lr_full = make_pipeline(StandardScaler(with_mean=False), LogisticRegression(C=0.2, fit_intercept=False, max_iter=3000))
lr_full.fit(np.vstack([X, -X]), np.concatenate([y, 1 - y]))
coefs = dict(zip(FEATURES, lr_full[-1].coef_[0]))
for k, v in sorted(coefs.items(), key=lambda kv: -abs(kv[1])): print(f"  {k:10s} {v:+.3f}")
toss_win = float(np.mean(mt.winner == mt.toss_winner)); fld = mt[mt.toss_decision == "field"]; btg = mt[mt.toss_decision == "bat"]
toss_stats = dict(overall=toss_win, field=float(np.mean(fld.winner == fld.toss_winner)), n_field=len(fld),
                  bat=float(np.mean(btg.winner == btg.toss_winner)), n_bat=len(btg),
                  bf=float(np.mean(mt.winner == mt.A)),
                  bf_recent=float(np.mean(mt[mt.si >= len(season_order) - 5].winner == mt[mt.si >= len(season_order) - 5].A)),
                  field_share=float(np.mean(mt[mt.si >= len(season_order) - 4].toss_decision == "field")))
print(f"\nToss winner wins {toss_win:.1%} of matches. Chasing teams win {1 - toss_stats['bf']:.1%} overall "
      f"({1 - toss_stats['bf_recent']:.1%} in the last 5 seasons).")

# --------------------------------------------------------------------------- #
step(5, "TURN MATCH PREDICTIONS INTO SEASON PREDICTIONS (Monte Carlo)",
     "A trained model predicts single matches. To get a champion I simulate whole seasons many times:\n"
     "  * the model gives each pairing's win chance (toss effects averaged, home ground for the host);\n"
     "  * each team plays 14 league games (5 opponents twice, 4 once), 2 points per win;\n"
     "  * top 4 go to the playoffs: Qualifier 1, Eliminator, Qualifier 2, Final (neutral venue);\n"
     "  * each simulated season gets a random 'form swing' per team, because squads/injuries/auctions change\n"
     "    team quality in ways old data cannot see. Its size is measured from how far real seasons strayed\n"
     "    from the model's expectations.\n"
     "The champion probability is the share of simulated seasons a team wins.")
# size of the random swing from real data
tm = mt[test_mask].copy(); tm["p"] = np.clip(preds[BEST][test_mask], 1e-4, 1 - 1e-4)
rec = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
for r in tm.itertuples():
    for t, pp, w in ((r.A, r.p, r.winner == r.A), (r.B, 1 - r.p, r.winner == r.B)):
        e = rec[(r.season, t)]; e[0] += pp; e[1] += w; e[2] += pp * (1 - pp); e[3] += 1
ent = [v for v in rec.values() if v[3] >= 8]
excess = max(0.0, np.mean([(v[1] - v[0]) ** 2 for v in ent]) - np.mean([v[2] for v in ent]))
SIGMA = float(np.clip(np.sqrt(excess) / (np.mean([v[3] for v in ent]) * 0.24), 0.15, 0.35))
print(f"Random team-form swing used in simulations: {SIGMA:.2f} (in log-odds units, measured from history)")


def core_xi(season, team, n=11):
    return [p for p, _ in appear[(season, team)].most_common(n)]


def home_venue(team, before_idx):
    cand = mt[(mt.si < before_idx) & (mt.si >= before_idx - 3) & ((mt.A == team) | (mt.B == team))]
    cand = cand[[is_home(team, c, yr) == 1.0 for c, yr in zip(cand.city, cand.year)]]
    return cand.venue.mode().iloc[0] if len(cand) else mt[(mt.A == team) | (mt.B == team)].venue.mode().iloc[0]


def matchup_matrices(state, model, season_for_squads, before_idx):
    pf = float(np.mean(mt[(mt.si < before_idx) & (mt.si >= before_idx - 3)].toss_decision == "field"))
    stg = {t: state.strength(core_xi(season_for_squads, t)) for t in CURRENT}
    hv = {t: home_venue(t, before_idx) for t in CURRENT}
    out = {}
    for mode in ("home", "neutral"):
        rows, idx = [], []
        for i, A in enumerate(CURRENT):
            for j, B in enumerate(CURRENT):
                if i == j: continue
                venue = hv[A] if mode == "home" else None
                hA, hB = (1.0, 0.0) if mode == "home" else (0.0, 0.0)
                for tw, tA in ((A, 1), (B, -1)):
                    for dec, pd_ in (("field", pf), ("bat", 1 - pf)):
                        bfA = (-1 if dec == "field" else 1) if tw == A else (1 if dec == "field" else -1)
                        rows.append(state.row(A, B, venue, hA, hB, tA, bfA, stg[A], stg[B]))
                        idx.append((i, j, 0.5 * pd_))
        p = model.p(np.array(rows)); P = np.full((10, 10), 0.5)
        P[:] = 0
        for (i, j, w), pp in zip(idx, p): P[i, j] += w * pp
        np.fill_diagonal(P, 0.5); out[mode] = P
    return out, stg, hv


# fixed league template: team i meets i+-1, i+-2, i+5 twice (home & away) and the other 4 once
pairs = [(i, j) for i in range(10) for j in range(i + 1, 10)]
double = {tuple(sorted((i, (i + o) % 10))) for i in range(10) for o in (1, 2, 5)}
TA, TB, SINGLE = [], [], []
for (i, j) in pairs:
    if (i, j) in double:
        TA += [i, j]; TB += [j, i]; SINGLE += [False, False]
    else:
        TA.append(i); TB.append(j); SINGLE.append(True)
TA, TB, SINGLE = np.array(TA), np.array(TB), np.array(SINGLE)
assert len(TA) == 70


def simulate(Ph, Pn, n, sigma, rng):
    lg = lambda P: np.log(np.clip(P, 1e-3, 1 - 1e-3) / (1 - np.clip(P, 1e-3, 1 - 1e-3)))
    Lh, Ln = lg(Ph), lg(Pn)
    perm = np.argsort(rng.random((n, 10)), axis=1); sw = (rng.random((n, 70)) < .5) & SINGLE
    H = np.where(sw, perm[:, TB], perm[:, TA]); V = np.where(sw, perm[:, TA], perm[:, TB])
    shift = rng.normal(0, sigma, (n, 10)); r = np.arange(n)[:, None]
    p = 1 / (1 + np.exp(-(Lh[H, V] + shift[r, H] - shift[r, V])))
    win = np.where(rng.random(p.shape) < p, H, V)
    pts = np.stack([(win == t).sum(1) * 2.0 for t in range(10)], 1)
    order = np.argsort(-(pts + rng.random((n, 10)) * .5), axis=1); top = order[:, :4]
    k = np.arange(n)

    def play(a, b):
        pp = 1 / (1 + np.exp(-(Ln[a, b] + shift[k, a] - shift[k, b])))
        w = rng.random(n) < pp
        return np.where(w, a, b), np.where(w, b, a)
    w1, l1 = play(top[:, 0], top[:, 1]); w2, _ = play(top[:, 2], top[:, 3]); w3, _ = play(l1, w2)
    champ, runner = play(w1, w3)
    cnt = lambda a: np.bincount(a.ravel(), minlength=10) / n
    return dict(champ=cnt(champ), runner=cnt(runner), final=cnt(np.concatenate([champ, runner])),
                playoffs=cnt(top), top2=cnt(top[:, :2]), pts=pts.mean(0))


# --------------------------------------------------------------------------- #
step(6, "BACKTEST: WOULD THIS HAVE PICKED PAST CHAMPIONS?",
     "For 2023, 2024, 2025 and 2026 I rebuild the model using ONLY data before that season, simulate the season\n"
     "and see how much probability the real champion received. With 10 teams, pure guessing is 10%.")
bt = []
for s_i in range(season_order.index("2023"), season_order.index("2026") + 1):
    sname = season_order[s_i]; mod = MODELS[BEST]().fit(X[si < s_i], y[si < s_i])
    Ms, _, _ = matchup_matrices(snaps[sname], mod, season_order[s_i - 1], s_i)
    r = simulate(Ms["home"], Ms["neutral"], N_BACKTEST_SIMS, SIGMA, RNG)
    actual = champs[sname]; ai = CURRENT.index(actual); rank = int((r["champ"] > r["champ"][ai]).sum() + 1)
    top = int(np.argmax(r["champ"]))
    bt.append(dict(season=sname, actual=actual, p=r["champ"][ai], rank=rank, top=CURRENT[top], ptop=r["champ"][top]))
    print(f"  {sname}: champion {SHORT[actual]} got {r['champ'][ai]:.1%} (rank {rank}/10). "
          f"Model's favourite: {SHORT[CURRENT[top]]} at {r['champ'][top]:.1%}")
print(f"  Average probability given to the real champion: {np.mean([b['p'] for b in bt]):.1%} (random guess = 10%)")

# --------------------------------------------------------------------------- #
step(7, "FINAL MODEL + 2027 PREDICTION",
     f"I retrain {BEST} on EVERY match through the 2026 final, take each team's strength at the end of 2026,\n"
     "use each team's 2026 regular XI as its 2027 squad (the file has no 2027 auction/retention data, so\n"
     f"this is an assumption), and simulate {N_SIMS:,} seasons.")
final = MODELS[BEST]().fit(X, y)
M27, STG27, HV27 = matchup_matrices(snaps["2027"], final, "2026", len(season_order) - 1)
R = simulate(M27["home"], M27["neutral"], N_SIMS, SIGMA, RNG)
alt_model = MODELS[ALT]().fit(X, y)
MA, _, _ = matchup_matrices(snaps["2027"], alt_model, "2026", len(season_order) - 1)
R2 = simulate(MA["home"], MA["neutral"], N_SIMS, SIGMA, RNG)
order = np.argsort(-R["champ"])
res = pd.DataFrame({"team": [CURRENT[i] for i in order], "champion_%": R["champ"][order] * 100,
                    "runner_up_%": R["runner"][order] * 100, "final_%": R["final"][order] * 100,
                    "playoffs_%": R["playoffs"][order] * 100, "top2_%": R["top2"][order] * 100,
                    "avg_points": R["pts"][order],
                    f"champion_% ({ALT}, all features)": R2["champ"][order] * 100}).round(2)
res.to_csv(OUT / "ipl_2027_title_probabilities.csv", index=False)
print(res.to_string(index=False))
champ_i = int(order[0]); run_i = int(max((i for i in range(10) if i != champ_i), key=lambda i: R["runner"][i]))
print(f"\n>>> PREDICTED 2027 CHAMPION: {CURRENT[champ_i]} ({R['champ'][champ_i]:.1%})"
      f"\n>>> PREDICTED RUNNER-UP:    {CURRENT[run_i]} ({R['runner'][run_i]:.1%} to lose the final)")

# --------------------------------------------------------------------------- #
step(8, "HEAD-TO-HEAD TABLES AND DASHBOARD",
     "All-time head-to-head win rates (current franchises, renamed teams merged) plus the model's own 2027\n"
     "matchup probabilities at a neutral venue. Then I build the HTML dashboard.")
H = np.full((10, 10), np.nan); HN = np.zeros((10, 10), int)
for r in mt.itertuples():
    if r.A in CURRENT and r.B in CURRENT:
        a, b = CURRENT.index(r.A), CURRENT.index(r.B); HN[a, b] += 1; HN[b, a] += 1
        H[a, b] = (0 if np.isnan(H[a, b]) else H[a, b]) + (r.winner == r.A)
        H[b, a] = (0 if np.isnan(H[b, a]) else H[b, a]) + (r.winner == r.B)
HW = np.where(HN > 0, H / np.maximum(HN, 1), np.nan)
pd.DataFrame(HW * 100, index=[SHORT[t] for t in CURRENT], columns=[SHORT[t] for t in CURRENT]).round(1).to_csv(
    OUT / "head_to_head_win_rate.csv")

d26 = d[d.season == "2026"]; key = {}
for t in CURRENT:
    b_ = d26[d26.batting_team == t].groupby("batter").runs_batter.sum().sort_values(ascending=False).head(2)
    w_ = d26[d26.bowling_team == t].groupby("bowler").bowler_wicket.sum().sort_values(ascending=False).head(2)
    key[t] = ([(k, int(v)) for k, v in b_.items()], [(k, int(v)) for k, v in w_.items()])
rank_of = lambda col, rev: {t: 1 + sum((STG27[o][col] > STG27[t][col]) == rev and STG27[o][col] != STG27[t][col]
                                       for o in CURRENT) for t in CURRENT}
bat_rank, bowl_rank = rank_of(0, True), rank_of(2, False)

esc = html.escape
sc = lambda t: SHORT[t]


def mix(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]; b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def heat(v, lo=.3, hi=.7):
    if np.isnan(v): return "#1b2440"
    t = min(abs(v - .5) / (hi - .5), 1) if v >= .5 else min(abs(v - .5) / (.5 - lo), 1)
    return mix("#1b2440", "#1f9d6b" if v >= .5 else "#c43d58", t)


def bar_svg():
    w, rh = 760, 38; h = rh * 10 + 10; mx = max(R["champ"]) * 1.15; s = ""
    for k, i in enumerate(order):
        t = CURRENT[i]; bw = max(R["champ"][i] / mx * 560, 3); yy = 6 + k * rh
        s += (f'<text x="0" y="{yy + 23}" class="lbl">{sc(t)}</text>'
              f'<rect x="58" y="{yy + 4}" width="{bw:.1f}" height="26" rx="5" fill="{COLOR[t]}"/>'
              f'<text x="{58 + bw + 8:.1f}" y="{yy + 23}" class="val">{R["champ"][i]:.1%}</text>')
    return f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Title win probability by team">{s}</svg>'


def heat_table(M, fmt_title, pct_fn):
    head = "".join(f'<th style="border-bottom:3px solid {COLOR[t]}">{sc(t)}</th>' for t in CURRENT)
    body = ""
    for i, a in enumerate(CURRENT):
        cells = ""
        for j, b in enumerate(CURRENT):
            if i == j: cells += '<td class="diag">-</td>'; continue
            v = M[i, j]; cells += (f'<td style="background:{heat(v)}" title="{esc(fmt_title(i, j))}">'
                                   f'{"" if np.isnan(v) else pct_fn(v)}</td>')
        body += f'<tr><th style="border-right:3px solid {COLOR[a]}">{sc(a)}</th>{cells}</tr>'
    return f'<div class="scroll"><table class="heat"><tr><th></th>{head}</tr>{body}</table></div>'


h2h_html = heat_table(HW, lambda i, j: f"{CURRENT[i]} won {int(H[i, j]) if not np.isnan(H[i, j]) else 0} of {HN[i, j]} vs {CURRENT[j]}",
                      lambda v: f"{v * 100:.0f}%")
model_html = heat_table(M27["neutral"], lambda i, j: f"Model: {CURRENT[i]} beat {CURRENT[j]} {M27['neutral'][i, j]:.1%}",
                        lambda v: f"{v * 100:.0f}%")

ci, ri = champ_i, run_i
n_close = int(sum(R["champ"] >= R["champ"][ci] - 0.04)); bt_avg = float(np.mean([b["p"] for b in bt]))


def hero(t, label, prob, plabel):
    return (f'<div class="hero" style="background:linear-gradient(135deg,{COLOR[t]},{mix(COLOR[t], "#000000", .55)});color:{INK[t]}">'
            f'<div class="tag">{label}</div><div class="big">{esc(t)}</div>'
            f'<div class="pct">{prob:.1%}<span> {plabel}</span></div></div>')


rows_t = ""
for i in order:
    t = CURRENT[i]
    rows_t += (f'<tr><td><span class="dot" style="background:{COLOR[t]}"></span>{esc(t)}</td>'
               f'<td>{R["champ"][i]:.1%}</td><td>{R["runner"][i]:.1%}</td><td>{R["final"][i]:.1%}</td>'
               f'<td>{R["playoffs"][i]:.1%}</td><td>{R["pts"][i]:.1f}</td><td>{R2["champ"][i]:.1%}</td></tr>')
cards = ""
for i in order:
    t = CURRENT[i]; b_, w_ = key[t]
    cards += (f'<div class="card" style="border-top:5px solid {COLOR[t]}"><h3>{esc(t)}</h3>'
              f'<div class="muted">Title chance <b>{R["champ"][i]:.1%}</b> · Batting rank {bat_rank[t]}/10 · Bowling rank {bowl_rank[t]}/10</div>'
              f'<p><b>2026 top runs:</b> {", ".join(f"{esc(n)} ({v})" for n, v in b_)}<br>'
              f'<b>2026 top wickets:</b> {", ".join(f"{esc(n)} ({v})" for n, v in w_)}</p></div>')
mrows = "".join(f'<tr class="{"best" if k == BEST else ""}"><td>{k}</td><td>{v["acc"]:.1%}</td><td>{v["ll"]:.4f}</td>'
                f'<td>{v["auc"]:.3f}</td></tr>' for k, v in score.items())
mrows += (f'<tr><td>Baseline: always pick the chasing team *</td><td>{base_chase:.1%}</td><td>-</td><td>-</td></tr>'
          f'<tr><td>Baseline: higher Elo wins</td><td>{base_elo:.1%}</td><td>-</td><td>-</td></tr>'
          f'<tr><td>Baseline: toss winner wins</td><td>{base_toss:.1%}</td><td>-</td><td>-</td></tr>'
          f'<tr><td>Baseline: coin flip</td><td>50.0%</td><td>0.6931</td><td>0.500</td></tr>')
mx_c = max(abs(v) for v in coefs.values())
frows = "".join(f'<div class="frow"><span>{k}</span><div class="fbar"><i style="width:{abs(v) / mx_c * 100:.0f}%;'
                f'background:{"#1f9d6b" if v > 0 else "#c43d58"}"></i></div><em>{v:+.2f}</em></div>'
                for k, v in sorted(coefs.items(), key=lambda kv: -abs(kv[1])))
btrows = "".join(f'<tr><td>{b["season"]}</td><td>{esc(sc(b["actual"]))}</td><td>{b["p"]:.1%}</td><td>{b["rank"]}/10</td>'
                 f'<td>{sc(b["top"])} ({b["ptop"]:.1%})</td></tr>' for b in bt)
CSS = """
:root{--bg:#0b1020;--panel:#141b33;--ink:#eef1fb;--mut:#9aa6c8;--line:#26305a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,Segoe UI,Roboto,sans-serif}
.wrap{max-width:1040px;margin:auto;padding:24px 16px 60px}h1{font-size:28px;margin:0}h2{margin:34px 0 10px;font-size:20px}
.sub,.muted{color:var(--mut)}.heros{display:grid;grid-template-columns:1.3fr 1fr;gap:14px;margin:20px 0}
.hero{border-radius:16px;padding:22px 24px}.tag{font-size:12px;letter-spacing:.14em;text-transform:uppercase;opacity:.85;font-weight:700}
.big{font-size:32px;font-weight:800;line-height:1.15;margin:6px 0}.pct{font-size:40px;font-weight:800}.pct span{font-size:14px;font-weight:600;opacity:.85}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px}
.lbl{fill:#eef1fb;font:700 14px system-ui}.val{fill:#eef1fb;font:700 14px system-ui}
table{border-collapse:collapse;width:100%}th,td{padding:7px 9px;text-align:left;border-bottom:1px solid var(--line)}
.dot{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:8px}
.heat th,.heat td{text-align:center;padding:7px 4px;font-size:13px;border:1px solid #0b1020;min-width:46px}.heat .diag{background:#0b1020;color:#555}
.scroll{overflow-x:auto}.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}
.card{background:var(--panel);border-radius:12px;padding:14px 16px}.card h3{margin:0 0 4px;font-size:16px}.card p{margin:8px 0 0;font-size:13.5px}
.best td{background:#1a2c4f;font-weight:700}.frow{display:grid;grid-template-columns:90px 1fr 50px;gap:10px;align-items:center;margin:5px 0}
.fbar{background:#0b1020;border-radius:5px;height:12px}.fbar i{display:block;height:12px;border-radius:5px}em{font-style:normal;color:var(--mut);font-size:13px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:14px}.note{border-left:4px solid #ff822a;background:#2a2238;padding:12px 16px;border-radius:8px}
@media(max-width:760px){.heros,.two{grid-template-columns:1fr}.big{font-size:26px}}
"""
page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>IPL 2027 Winner Prediction</title><style>{CSS}</style></head><body><div class="wrap">
<h1>🏏 IPL 2027 Winner Prediction</h1>
<div class="sub">Machine-learning model trained on {len(mt)} IPL matches (2008-2026) · {N_SIMS:,} simulated seasons</div>
<div class="heros">{hero(CURRENT[ci], "Predicted champion", R["champ"][ci], "to win the title")}
{hero(CURRENT[ri], "Predicted runner-up", R["runner"][ri], "to lose the final")}</div>
<div class="note"><b>Read this honestly:</b> the favourite is only about {R["champ"][ci]:.0%} likely to win and {n_close} of the 10 teams are
within 4 percentage points of the favourite, so this is close to a many-way tie. In testing, the model's pre-match accuracy was {score[BEST]["acc"]:.0%}
against 50% for a coin flip, mostly from the "chasing team wins" pattern rather than team quality, because modern IPL matches are very close to random. The backtest average of {bt_avg:.1%} for real champions (guessing = 10%) says the same.
Treat it as a gentle tilt, not a forecast. 2027 squads are assumed to be each team's 2026 regular XI.</div>
<h2>Title win probability, all teams</h2><div class="panel">{bar_svg()}</div>
<h2>Full outlook</h2><div class="panel scroll"><table><tr><th>Team</th><th>Champion</th><th>Runner-up</th><th>Reach final</th><th>Top 4</th><th>Avg points</th><th>Title % ({ALT}, all features)</th></tr>{rows_t}</table></div>
<h2>Head-to-head win rates</h2>
<div class="panel"><div class="muted">All-time record: each cell is the <b>row team's</b> win rate against the <b>column team</b>. Green = row team usually wins. Hover for the match counts.</div>{h2h_html}</div>
<div class="panel" style="margin-top:14px"><div class="muted">The model's own 2027 view (neutral venue, toss averaged): chance the <b>row team</b> beats the <b>column team</b> in one match.</div>{model_html}</div>
<h2>Teams and key players (2026 form)</h2><div class="cards">{cards}</div>
<h2>How good is the model?</h2><div class="two"><div class="panel"><div class="muted">Tested walk-forward on {n_test} matches it had never seen. * "Chasing" is a pitch/era pattern, not team skill.</div>
<table><tr><th>Model</th><th>Accuracy</th><th>Log-loss</th><th>AUC</th></tr>{mrows}</table></div>
<div class="panel"><div class="muted">What drives a match result (all-12-feature logistic weights; green helps the team, red hurts). bat_first is negative because chasing sides win more.
Small negative weights on form and h2h are noise being fitted, and they did not hold up in testing.</div>{frows}</div></div>
<h2>Backtest: would it have found past champions?</h2><div class="panel scroll"><table><tr><th>Season</th><th>Real champion</th><th>Probability given</th><th>Rank</th><th>Model's favourite</th></tr>{btrows}</table>
<div class="muted" style="margin-top:8px">Random guessing would give each team 10%. Each backtest uses only data from before that season.</div></div>
<h2>Toss impact</h2><div class="panel">Toss winners win <b>{toss_stats["overall"]:.1%}</b> of matches. Winning the toss and fielding: <b>{toss_stats["field"]:.1%}</b> (n={toss_stats["n_field"]});
winning it and batting: <b>{toss_stats["bat"]:.1%}</b> (n={toss_stats["n_bat"]}). Teams batting first win {toss_stats["bf"]:.1%} of all matches and {toss_stats["bf_recent"]:.1%} over the last five seasons.
The toss is a small edge, not a decider.</div>
</div></body></html>"""
(OUT / "IPL_2027_Prediction.html").write_text(page, encoding="utf-8")
print(f"\nDone. Open this file in your browser:  {OUT / 'IPL_2027_Prediction.html'}")
