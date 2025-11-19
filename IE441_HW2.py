import pandas as pd
import pulp
from collections import deque

# ============================================================
# 1) CREATE DATASET
# ============================================================

def create_project_dataframe():
    data = [
        ("A1",  "",                    21, 483, 14, 731),
        ("A2",  "",                    35, 652, 29, 1071),
        ("A3",  "A2",                  34, 114, 22, 146),
        ("A4",  "A2",                  34, 281, 24, 428),
        ("A5",  "A2, A1",              17, 159, 11, 261),
        ("A6",  "A4, A3, A5, A2, A1",  25, 665, 17, 1160),
        ("A7",  "A5, A6",              40, 333, 34, 595),
        ("A8",  "A2, A4, A3",          10, 664, 8, 1126),
        ("A9",  "A4, A3, A5, A6",      22, 209, 18, 322),
        ("A10", "A6, A5, A2",          15, 323, 15, 420),
        ("A11", "A10, A4",             21, 474, 16, 729),
        ("A12", "A5, A4",              38, 844, 27, 1184),
        ("A13", "A7, A8, A10",         32, 492, 30, 741),
        ("A14", "A12, A1, A6, A2",     17, 669, 11, 953),
        ("A15", "A13, A8, A2, A10, A6",36, 279, 29, 408),
        ("A16", "A10, A13, A2, A15",   32, 579, 27, 943),
        ("A17", "A15, A5, A12, A13, A14",33,429, 31, 738),
        ("A18", "A6, A4, A1, A5, A9",  31, 521, 31, 865),
        ("A19", "A15, A12",            39, 248, 32, 421),
        ("A20", "A12, A7, A16, A15",   14, 135, 14, 183),
    ]

    df = pd.DataFrame(
        data,
        columns=[
            "Activity", "Predecessors",
            "Normal_Duration", "Normal_Cost",
            "Crash_Duration",  "Crash_Cost"
        ]
    )

    df["Pred_List"] = df["Predecessors"].apply(
        lambda s: [p.strip() for p in s.split(",") if p.strip()]
    )

    def slope(row):
        if row.Normal_Duration == row.Crash_Duration:
            return 0.0
        return (row.Crash_Cost - row.Normal_Cost) / (row.Normal_Duration - row.Crash_Duration)

    df["Crash_Slope"] = df.apply(slope, axis=1)

    return df


# ============================================================
# 2) CPM USING EARLIEST START TIME LP (FIND CRITICAL PATH)
# ============================================================

def solve_cpm_lp(df, duration_column="Normal_Duration"):
    activities = df["Activity"].tolist()
    preds = {row.Activity: row.Pred_List for _, row in df.iterrows()}

    model = pulp.LpProblem("CPM", pulp.LpMinimize)

    ES = pulp.LpVariable.dicts("ES", activities, lowBound=0)
    T = pulp.LpVariable("T", lowBound=0)

    dur = dict(zip(df.Activity, df[duration_column]))

    # Precedence constraints
    for j in activities:
        for i in preds[j]:
            model += ES[j] >= ES[i] + dur[i]

    # T must be >= every EF
    for i in activities:
        model += T >= ES[i] + dur[i]

    # Minimize project completion time
    model += T
    model.solve(pulp.PULP_CBC_CMD(msg=False))

    ES_val = {a: ES[a].value() for a in activities}
    EF_val = {a: ES_val[a] + dur[a] for a in activities}
    T_star = T.value()

    # Build successor list for backward pass
    succ = {a: [] for a in activities}
    for j in activities:
        for i in preds[j]:
            succ[i].append(j)

    # Topological sorting
    indeg = {a: 0 for a in activities}
    for j in activities:
        for i in preds[j]:
            indeg[j] += 1

    q = deque([a for a in activities if indeg[a] == 0])
    topo = []
    while q:
        x = q.popleft()
        topo.append(x)
        for y in succ[x]:
            indeg[y] -= 1
            if indeg[y] == 0:
                q.append(y)

    # Backward pass
    LF, LS = {}, {}
    for a in reversed(topo):
        if len(succ[a]) == 0:
            LF[a] = T_star
        else:
            LF[a] = min(LS[s] for s in succ[a])
        LS[a] = LF[a] - dur[a]

    slack = {a: LS[a] - ES_val[a] for a in activities}
    critical_activities = [a for a in activities if abs(slack[a]) < 1e-6]

    return {
        "ES": ES_val,
        "EF": EF_val,
        "T": T_star,
        "slack": slack,
        "critical_activities": critical_activities,
    }


# ============================================================
# 3) LP MODEL FOR MIN-COST SCHEDULE GIVEN A DEADLINE T
# ============================================================

def solve_direct_cost_for_deadline(df, deadline_T):
    activities = df["Activity"].tolist()
    preds = {row.Activity: row.Pred_List for _, row in df.iterrows()}

    model = pulp.LpProblem("TimeCost", pulp.LpMinimize)

    s = pulp.LpVariable.dicts("start", activities, lowBound=0)
    d = pulp.LpVariable.dicts("dur", activities, lowBound=0)

    direct_cost_terms = []

    for _, row in df.iterrows():
        a = row.Activity

        model += d[a] >= row.Crash_Duration
        model += d[a] <= row.Normal_Duration

        if row.Normal_Duration == row.Crash_Duration:
            model += d[a] == row.Normal_Duration
            direct_cost_terms.append(row.Normal_Cost)
        else:
            slope = row.Crash_Slope
            direct_cost_terms.append(row.Normal_Cost + slope * (row.Normal_Duration - d[a]))

    for _, row in df.iterrows():
        j = row.Activity
        for i in preds[j]:
            model += s[j] >= s[i] + d[i]

    for a in activities:
        model += s[a] + d[a] <= deadline_T

    model += pulp.lpSum(direct_cost_terms)

    model.solve(pulp.PULP_CBC_CMD(msg=False))

    status = pulp.LpStatus[model.status]
    if status != "Optimal":
        return {"feasible": False}

    return {
        "feasible": True,
        "direct_cost": pulp.value(model.objective),
        "start_times": {a: s[a].value() for a in activities},
        "durations": {a: d[a].value() for a in activities},
    }


# ============================================================
# 4) FULL TIME–COST TRADE-OFF OVER ALL T
# ============================================================

def run_time_cost_analysis(df, due_date=220, penalty_per_day=150):
    normal = solve_cpm_lp(df, "Normal_Duration")
    crash  = solve_cpm_lp(df, "Crash_Duration")

    T_max = int(round(normal["T"]))
    T_min = int(round(crash["T"]))

    print(f"Normal project duration: {T_max}")
    print(f"Fully crashed duration : {T_min}")

    start_T = max(due_date, T_min)
    results = []

    for T in range(start_T, T_max + 1):
        sol = solve_direct_cost_for_deadline(df, T)
        if not sol["feasible"]:
            continue

        direct = sol["direct_cost"]
        late_days = max(0, T - due_date)
        penalty = late_days * penalty_per_day
        total = direct + penalty

        results.append({
            "T": T,
            "DirectCost": direct,
            "LateDays": late_days,
            "Penalty": penalty,
            "TotalCost": total,
            "durations": sol["durations"],
            "start_times": sol["start_times"],
        })

    print("\nT   Direct     Penalty     Total")
    for r in results:
        print(f"{r['T']:3d} {r['DirectCost']:10.1f} {r['Penalty']:10.1f} {r['TotalCost']:10.1f}")

    best = min(results, key=lambda r: r["TotalCost"])
    return best, results


# ============================================================
# 5) MAIN RUN
# ============================================================

if __name__ == "__main__":
    df = create_project_dataframe()

    # --- CRITICAL PATH UNDER NORMAL DURATIONS ---
    cpm = solve_cpm_lp(df, "Normal_Duration")
    print("\n=== NORMAL CPM RESULTS ===")
    print("Project duration:", cpm["T"])
    print("Critical activities:", cpm["critical_activities"])

    # --- TIME COST TRADEOFF ---
    best, all_results = run_time_cost_analysis(df, due_date=220, penalty_per_day=150)

    print("\n=== BEST SCENARIO ===")
    print("Best completion time:", best["T"])
    print("Direct cost:", best["DirectCost"])
    print("Penalty:", best["Penalty"])
    print("Total cost:", best["TotalCost"])

    print("\nDurations chosen (see crash vs normal):")
    for _, row in df.iterrows():
        a = row.Activity
        print(f"{a}: chosen={best['durations'][a]:.1f}, normal={row.Normal_Duration}, crash={row.Crash_Duration}")
