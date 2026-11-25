# Plan A: coefficients best first, each over special-q 1..2^32 (one base unit each). Plan B: the
# same order, each over 1..2^33 (1 + 0.86 units: the band 2^32..2^33 has 0.86 of the roots below,
# with the same hits per root and pace). Good hits per hit: each coefficient's share of the e0 best
# 10,000 over its share of hits (by_ad.txt, by_ad_c208.txt: their mean; the C214's alone for x10,
# x12), times a band factor for the hits above 2^32 (1.00, or 1.08 as on the C208). Mean over the
# hits of the budget (README.md here, "The band in the first pass").   python3 plans.py
coef = [('x1', (1.20 + 1.27) / 2), ('x2', (1.17 + 1.21) / 2), ('x4', (1.09 + 1.11) / 2), ('x3', (1.11 + 1.00) / 2),
        ('x6', (0.97 + 1.09) / 2), ('x8', (0.96 + 1.04) / 2), ('x5', (1.01 + 0.99) / 2), ('x10', 1.04), ('x12', 1.02)]
def plan(budget, band, factor):
    used = good = 0.0
    names = []
    for name, f in coef:
        for w, q in [(1.0, f)] + ([(0.86, f * factor)] if band else []):
            take = min(w, budget - used)
            if take <= 0:
                break
            used += take
            good += take * q
        names.append(name)
        if used >= budget - 1e-9:
            break
    return good / used, names
for budget in (4, 6, 9):
    a, na = plan(budget, False, 1.0)
    for factor in (1.00, 1.08):
        b, nb = plan(budget, True, factor)
        print('budget %d base units: A (to 2^32) %s mean %.3f | B (to 2^33, band x%.2f) %s mean %.3f | B/A %.3f' % (
            budget, ','.join(na), a, factor, ','.join(nb), b, b / a))
