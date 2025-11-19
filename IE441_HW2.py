import pandas as pd
import pulp
from collections import deque

# -------------------------------------------------------------------
# 1) VERİ SETİ: Aktiviteler, öncüller, süreler, maliyetler
# -------------------------------------------------------------------

def create_project_dataframe():
    data = [
        ("A1",  "",                    21, 483, 14, 731),
        ("A2",  "",                    35, 652, 29, 1071),
        ("A3",  "A2",                  34, 114, 22, 146),
        ("A4",  "A2",                  34, 281, 24, 428),
        ("A5",  "A2, A1",              17, 159, 11, 261),
        ("A6",  "A4, A3, A5, A2, A1",  25, 665, 17, 1160),
        ("A7",  "A5, A6",              40, 333, 34, 595),
        ("A8",  "A2, A4, A3",          10, 664,  8, 1126),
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

    # Önce/sonra ilişkilerini listeye dönüştür
    df["Pred_List"] = df["Predecessors"].apply(
        lambda s: [p.strip() for p in s.split(",") if p.strip()]
    )

    # Lineer crash maliyet eğimi
    def slope(row):
        if row.Normal_Duration == row.Crash_Duration:
            return 0.0
        return (row.Crash_Cost - row.Normal_Cost) / (row.Normal_Duration - row.Crash_Duration)

    df["Crash_Slope"] = df.apply(slope, axis=1)

    return df


# -------------------------------------------------------------------
# 2) CPM – LP ile kritik yol ve proje süresi (verilen süre kolonuna göre)
# -------------------------------------------------------------------

def solve_cpm_lp(df, duration_column="Normal_Duration"):
    activities = df["Activity"].tolist()
    preds = {row.Activity: row.Pred_List for _, row in df.iterrows()}
    dur = dict(zip(df.Activity, df[duration_column]))

    model = pulp.LpProblem("CPM", pulp.LpMinimize)

    # ES_i ≥ 0
    ES = pulp.LpVariable.dicts("ES", activities, lowBound=0)
    # Proje bitiş zamanı
    T = pulp.LpVariable("T", lowBound=0)

    # Öncelik kısıtları: ES_j ≥ ES_i + d_i  (her öncül için)
    for j in activities:
        for i in preds[j]:
            model += ES[j] >= ES[i] + dur[i], f"prec_{i}_{j}"

    # T ≥ EF_i
    for i in activities:
        model += T >= ES[i] + dur[i], f"makespan_{i}"

    # Amaç: proje süresini minimize et
    model += T

    model.solve(pulp.PULP_CBC_CMD(msg=False))

    ES_val = {a: ES[a].value() for a in activities}
    EF_val = {a: ES_val[a] + dur[a] for a in activities}
    T_star = T.value()

    # Successor list
    succ = {a: [] for a in activities}
    for j in activities:
        for i in preds[j]:
            succ[i].append(j)

    # Topolojik sıralama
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

    # Geri geçiş – LF, LS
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


# -------------------------------------------------------------------
# 3) Tek bir deadline T için time–cost LP: direkt maliyet minimizasyonu
# -------------------------------------------------------------------

def solve_direct_cost_for_deadline(df, deadline_T):
    activities = df["Activity"].tolist()
    preds = {row.Activity: row.Pred_List for _, row in df.iterrows()}

    model = pulp.LpProblem("TimeCost", pulp.LpMinimize)

    s = pulp.LpVariable.dicts("start", activities, lowBound=0)
    d = pulp.LpVariable.dicts("dur",   activities, lowBound=0)

    direct_cost_terms = []

    for _, row in df.iterrows():
        a = row.Activity

        # Süre sınırları (crash ≤ d ≤ normal)
        model += d[a] >= row.Crash_Duration
        model += d[a] <= row.Normal_Duration

        if row.Normal_Duration == row.Crash_Duration:
            # Süre sabitse
            model += d[a] == row.Normal_Duration
            direct_cost_terms.append(row.Normal_Cost)
        else:
            slope = row.Crash_Slope
            # C(a) = C_N + slope * (Normal - d)
            direct_cost_terms.append(row.Normal_Cost + slope * (row.Normal_Duration - d[a]))

    # Öncelik kısıtları: s_j ≥ s_i + d_i
    for _, row in df.iterrows():
        j = row.Activity
        for i in preds[j]:
            model += s[j] >= s[i] + d[i], f"prec_{i}_{j}"

    # Deadline: tüm aktiviteler T'den önce bitsin
    for a in activities:
        model += s[a] + d[a] <= deadline_T, f"deadline_{a}"

    # Amaç: toplam direkt maliyet
    model += pulp.lpSum(direct_cost_terms)

    model.solve(pulp.PULP_CBC_CMD(msg=False))

    status = pulp.LpStatus[model.status]
    if status != "Optimal":
        return {"feasible": False, "status": status}

    direct_cost = pulp.value(model.objective)
    start_times = {a: s[a].value() for a in activities}
    durations   = {a: d[a].value() for a in activities}

    return {
        "feasible": True,
        "status": status,
        "direct_cost": direct_cost,
        "start_times": start_times,
        "durations": durations,
    }


# -------------------------------------------------------------------
# 4)Finding critical path scenario based
# -------------------------------------------------------------------

def critical_from_solution(df, start_times, durations):
    activities = df["Activity"].tolist()
    preds = {row.Activity: row.Pred_List for _, row in df.iterrows()}
    succ = {a: [] for a in activities}

    for j in activities:
        for i in preds[j]:
            succ[i].append(j)

    ES = start_times
    EF = {a: ES[a] + durations[a] for a in activities}
    T = max(EF.values())

    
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

    LF, LS = {}, {}
    for a in reversed(topo):
        if len(succ[a]) == 0:
            LF[a] = T
        else:
            LF[a] = min(LS[s] for s in succ[a])
        LS[a] = LF[a] - durations[a]

    slack = {a: LS[a] - ES[a] for a in activities}
    critical = [a for a in activities if abs(slack[a]) < 1e-6]

    return T, ES, EF, slack, critical


# -------------------------------------------------------------------
# 5) Time-cost trade off analysis
# -------------------------------------------------------------------

def run_time_cost_analysis(df, due_date=220, penalty_per_day=150):

    normal = solve_cpm_lp(df, "Normal_Duration")
    crash  = solve_cpm_lp(df, "Crash_Duration")
    T_max = int(round(normal["T"]))
    T_min = int(round(crash["T"]))

    print(f"Normal project duration : {T_max}")
    print(f"Fully crashed duration  : {T_min}")

    start_T = max(due_date, T_min)
    all_results = []

    for T in range(start_T, T_max + 1):
        lp_res = solve_direct_cost_for_deadline(df, T)
        if not lp_res["feasible"]:
            continue

        direct = lp_res["direct_cost"]
        late_days = max(0, T - due_date)
        penalty = late_days * penalty_per_day
        total = direct + penalty

        
        scen_T, ES, EF, slack, crit = critical_from_solution(
            df, lp_res["start_times"], lp_res["durations"]
        )

        all_results.append({
            "T": T,
            "DirectCost": direct,
            "LateDays": late_days,
            "Penalty": penalty,
            "TotalCost": total,
            "durations": lp_res["durations"],
            "start_times": lp_res["start_times"],
            "critical_activities": crit,
        })

    print("\nTime–cost iterations (summary):")
    print("T   Direct      Penalty     Total")
    for r in all_results:
        print(f"{r['T']:3d}  {r['DirectCost']:10.1f}  {r['Penalty']:10.1f}  {r['TotalCost']:10.1f}")

    best = min(all_results, key=lambda r: r["TotalCost"])
    return best, all_results


# -------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------

if __name__ == "__main__":
    df = create_project_dataframe()

    # 1) Normal CPM
    cpm_res = solve_cpm_lp(df, "Normal_Duration")
    print("=== CPM with normal durations ===")
    print("Project duration (normal) :", cpm_res["T"])
    print("Critical activities       :", cpm_res["critical_activities"])
    print()

    # 2) Time–cost trade-off analysis
    best, all_rows = run_time_cost_analysis(df, due_date=220, penalty_per_day=150)

    print("\n=== BEST SCENARIO (with penalty) ===")
    print("Best completion time T*   :", best["T"])
    print("Total project cost        :", best["TotalCost"])
    print("Direct cost               :", best["DirectCost"])
    print("Late days                 :", best["LateDays"])
    print("Penalty                   :", best["Penalty"])
    print("Critical activities in best scenario:", best["critical_activities"])

    print("\nChosen durations (if < normal → crashed):")
    for _, row in df.iterrows():
        a = row.Activity
        chosen = best["durations"][a]
        print(f"{a}: {chosen:.1f}  (normal={row.Normal_Duration}, crash={row.Crash_Duration})")
