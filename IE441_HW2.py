import pandas as pd
import pulp as pl

# ============================================================
# 0) DATA: ACTIVITIES, DURATIONS, COSTS
# ============================================================

activities = [
    ("A1",  [],                                      21, 483, 14, 731),
    ("A2",  [],                                      35, 652, 29, 1071),
    ("A3",  ["A2"],                                   34, 114, 22, 146),
    ("A4",  ["A2"],                                   34, 281, 24, 428),
    ("A5",  ["A2", "A1"],                             17, 159, 11, 261),
    ("A6",  ["A4", "A3", "A5", "A2", "A1"],           25, 665, 17, 1160),
    ("A7",  ["A5", "A6"],                             40, 333, 34, 595),
    ("A8",  ["A2", "A4", "A3"],                       10, 664, 8, 1126),
    ("A9",  ["A4", "A3", "A5", "A6"],                 22, 209, 18, 322),
    ("A10", ["A6", "A5", "A2"],                       15, 323, 15, 420),
    ("A11", ["A10", "A4"],                            21, 474, 16, 729),
    ("A12", ["A5", "A4"],                             38, 844, 27, 1184),
    ("A13", ["A7", "A8", "A10"],                      32, 492, 30, 741),
    ("A14", ["A12", "A1", "A6", "A2"],                17, 669, 11, 953),
    ("A15", ["A13", "A8", "A2", "A10", "A6"],         36, 279, 29, 408),
    ("A16", ["A10", "A13", "A2", "A15"],              32, 579, 27, 943),
    ("A17", ["A15", "A5", "A12", "A13", "A14"],       33, 429, 31, 738),
    ("A18", ["A6", "A4", "A1", "A5", "A9"],           31, 521, 31, 865),
    ("A19", ["A15", "A12"],                           39, 248, 32, 421),
    ("A20", ["A12", "A7", "A16", "A15"],              14, 135, 14, 183),
]

names = [a for a, *_ in activities]
preds = {a: P for a, P, *_ in activities}
d_norm = {a: d for a, _, d, *_ in activities}
d_crash = {a: dc for a, _, _, _, dc, _ in activities}
c_norm = {a: cn for a, _, _, cn, _, _ in activities}
c_crash = {a: cc for a, _, _, _, _, cc in activities}


# ============================================================
# 1) CPM COMPUTATION (ES, EF, LS, LF, SLACK, CRITICAL ACTIVITIES)
# ============================================================

def cpm(durations):
    # Successor list
    succs = {a: [] for a in names}
    for a in names:
        for p in preds[a]:
            succs[p].append(a)

    # Forward pass
    ES, EF = {}, {}
    for a in names:
        if not preds[a]:
            ES[a] = 0.0
        else:
            ES[a] = max(EF[p] for p in preds[a])
        EF[a] = ES[a] + durations[a]

    # Terminal activities
    terminal = [a for a in names if not succs[a]]

    # Project completion time = max EF among terminals
    T = max(EF[a] for a in terminal)

    # Backward pass
    LS, LF = {}, {}
    for a in reversed(names):
        if a in terminal:
            LF[a] = T
        else:
            LF[a] = min(LS[s] for s in succs[a])
        LS[a] = LF[a] - durations[a]

    slack = {a: LS[a] - ES[a] for a in names}
    crit_acts = [a for a in names if abs(slack[a]) < 1e-9]

    return T, crit_acts, ES, EF, LS, LF, slack


print("=== CPM (forward–backward pass) with normal durations ===")
T_norm, crit_acts, ES, EF, LS, LF, slack = cpm(d_norm)
print(f"Project duration (normal) = {T_norm}")
print("Critical activities:", crit_acts)
print()

# Critical paths (DFS within critical activities)
succs = {a: [] for a in names}
for a in names:
    for p in preds[a]:
        succs[p].append(a)

terminal = [a for a in names if not succs[a]]
starts = [a for a in names if not preds[a]]

crit_paths = []

def dfs(path):
    last = path[-1]
    if last in terminal:
        crit_paths.append(path[:])
        return
    for s in succs[last]:
        if s in crit_acts and abs(ES[s] - EF[last]) < 1e-9:
            dfs(path + [s])

for s in starts:
    if s in crit_acts:
        dfs([s])

print("Critical paths:")
for p in crit_paths:
    print(" -> ".join(p))
print()

print("Activity times and slack:")
for a in names:
    print(
        f"{a}: ES={ES[a]:6.1f}, EF={EF[a]:6.1f}, "
        f"LS={LS[a]:6.1f}, LF={LF[a]:6.1f}, Slack={slack[a]:6.1f}"
    )
print()


# ============================================================
# 2) CRITICAL PATH VIA LP (EARLIEST START TIME FORMULATION)
# ============================================================

def solve_critical_path_lp(durations):
    """
    LP formulation with earliest start times t_i (AoN version of lecture notation).

        min   T
        s.t.  t_j >= t_i + d_i   for all (i -> j)
              T   >= t_i + d_i   for all i
              t_i >= 0
    """
    t = pl.LpVariable.dicts("t", names, lowBound=0)
    T = pl.LpVariable("T", lowBound=0)

    m = pl.LpProblem("CriticalPathLP", pl.LpMinimize)

    # precedence constraints
    for j in names:
        if preds[j]:
            for i in preds[j]:
                m += t[j] >= t[i] + durations[i]
        else:
            m += t[j] >= 0

    # project completion
    for i in names:
        m += T >= t[i] + durations[i]

    m += T  # objective

    m.solve(pl.PULP_CBC_CMD(msg=False))

    t_sol = {i: pl.value(t[i]) for i in names}
    T_star = pl.value(T)
    return T_star, t_sol

print("=== LP formulation for Critical Path (AoN) ===")
T_lp, t_sol = solve_critical_path_lp(d_norm)
print("LP project duration (T*) =", T_lp)
print("Difference vs CPM       =", T_lp - T_norm)
print()


# ============================================================
# 3) SLOPE AND INTERCEPT COMPUTATION (C_i(y_i) = b_i - a_i y_i)
# ============================================================

slopes = {}
intercepts = {}
for a in names:
    if d_norm[a] == d_crash[a]:
        slopes[a] = 0.0
        intercepts[a] = c_norm[a]
    else:
        a_i = (c_crash[a] - c_norm[a]) / (d_norm[a] - d_crash[a])
        b_i = c_norm[a] + a_i * d_norm[a]
        slopes[a] = a_i
        intercepts[a] = b_i

df_params = pd.DataFrame({
    'activity': names,
    'd_norm': [d_norm[a] for a in names],
    'd_crash': [d_crash[a] for a in names],
    'c_norm': [c_norm[a] for a in names],
    'c_crash': [c_crash[a] for a in names],
    'a_i (slope)': [slopes[a] for a in names],
    'b_i (intercept)': [intercepts[a] for a in names],
})
print("=== Time–cost parameters (a_i, b_i) ===")
print(df_params.to_string(index=False))
print()


# ============================================================
# 4) TERMINAL ACTIVITIES (not used as predecessor by any other)
# ============================================================

terminal_activities = [
    a for a in names
    if all(a not in P for _, P, *_ in activities)
]

print("Terminal activities (no successors):", terminal_activities)
print()


# ============================================================
# 5) TIME–COST TRADE-OFF LP (AoN, FIXED PRECEDENCE)
# ============================================================

def solve_time_cost_lp(T_target):
    """
    Time–Cost Trade-off LP (AoN, consistent with lecture slides).

    Variables:
        t[i] : start time of activity i
        y[i] : duration of activity i

    Parameters:
        d_norm[i], d_crash[i]
        C_i(y_i) = b_i - a_i y_i

    Model:
        min   sum_i (b_i - a_i y_i)
        s.t.  t[i] >= t[p] + y[p]   for all i, p in Pred(i)
              d_crash[i] <= y[i] <= d_norm[i]
              t[i] >= 0
              t[i] + y[i] <= T_target  for all terminal activities i
    """
    t = pl.LpVariable.dicts("t", names, lowBound=0)
    y = pl.LpVariable.dicts("y", names)

    m = pl.LpProblem(f"TimeCost_T{T_target}", pl.LpMinimize)

    # objective
    m += pl.lpSum(intercepts[i] - slopes[i] * y[i] for i in names)

    # duration bounds
    for i in names:
        m += y[i] >= d_crash[i]
        m += y[i] <= d_norm[i]

    # precedence (corrected): t[i] >= t[p] + y[p]
    for i in names:
        if preds[i]:
            for p in preds[i]:
                m += t[i] >= t[p] + y[p]
        else:
            m += t[i] >= 0

    # project completion constraint: terminal activities must finish by T_target
    for i in terminal_activities:
        m += t[i] + y[i] <= T_target

    m.solve(pl.PULP_CBC_CMD(msg=False))

    status = pl.LpStatus[m.status]
    if status != "Optimal":
        print(f"Warning: status {status} for T={T_target}")

    y_sol = {i: pl.value(y[i]) for i in names}
    t_sol = {i: pl.value(t[i]) for i in names}
    direct_cost = pl.value(m.objective)

    return direct_cost, y_sol, t_sol


print("=== Example: Time–cost LP for T = 220 ===")
direct_220, y_220, t_220 = solve_time_cost_lp(220)
print(f"Direct project cost at T=220: {direct_220:.2f}")
print("Chosen durations y_i (T=220):")
for a in names:
    print(f"{a}: y={y_220[a]:5.1f}  (norm={d_norm[a]}, crash={d_crash[a]})")
print()


# ============================================================
# 6) SUMMARY TABLE FOR ALL T FROM 248 DOWN TO 220 + BEST T*
# ============================================================

due_date = 220
penalty = 150

# iterate T from current normal duration (T_norm) down to deadline (220)
T_values = list(range(int(T_norm), due_date - 1, -1))

rows = []
for T_target in T_values:
    direct, _, _ = solve_time_cost_lp(T_target)
    rows.append((T_target, direct))

results_df = pd.DataFrame(rows, columns=["T", "DirectCost"])

results_df["Penalty"] = results_df["T"].apply(
    lambda T: penalty * max(0, T - due_date)
)
results_df["TotalCost"] = results_df["DirectCost"] + results_df["Penalty"]

print("=== Time–cost summary (direct + penalty) for all T from 248 to 220 ===")
print(results_df.to_string(index=False))
print()

best_row = results_df.loc[results_df["TotalCost"].idxmin()]
print("=== Best completion time (with penalty) ===")
print(best_row)
print()

print(f"Optimal T* = {best_row['T']} days")
print(f"Direct cost at T* = {best_row['DirectCost']:.2f}")
print(f"Total  cost at T* = {best_row['TotalCost']:.2f}")
