"""Two sets of periods for the M(13) selector. All coordinates here are absolute."""
import check_free_13_windows as w
import window_selector_13 as adaptive


# The left condition and the A groups must always use the same set of passes.
SETS = {
    "original": w.EARLY,
    "first": (17, 19, 23, 29, 31, 35, 55),
    "five": (17, 19, 23, 35, 55),
    "nine": (17, 19, 23, 29, 31, 35, 49, 55, 65),
}


def b_bits(rule):
    return ((1 << len(rule.chain))-1) & ~rule.reject_bits


def project(domain, kept, hits, holes, raw, positive):
    """Lift any original phase to a surviving slot, weakening the selector if needed.

    The new slot covers at least the old target cells. For negative tests it
    reports only hits shared by all its preimages, for positive tests their union.
    """
    target = {a: holes & hits[a] for a in domain}
    tags = {a: raw[a] for a in kept}
    image = {a: a for a in kept}
    for a in domain:
        if a in tags:
            continue
        candidates = [b for b in kept if not target[a] & ~target[b]]
        if not candidates:
            raise ValueError("unrepresented phase after dominance")
        # Prefer a replacement which needs no change in its boundary tag.
        b = min(candidates, key=lambda x: ((tags[x] & ~raw[a] & ~positive).bit_count(), x))
        image[a] = b
        tags[b] = (tags[b] & raw[a]) | ((tags[b] | raw[a]) & positive)
    return tags, image


def phase_data(job, inputs, holes, j, domain):
    """Use exactly the slot order and dominance rule of search_partition."""
    q = w.base.PERIODS[j]
    rule = job.rule
    kept = w.base.cuda.undominated(holes, domain, inputs.hits[j], q, w.GAP[q])
    early = q in job.periods
    origin = w.hole(job.i)+1
    raw = dict.fromkeys(domain, 0)
    for bit, x in enumerate(rule.chain+rule.left):
        if not early and not (b_bits(rule) & (1 << bit)):
            continue
        for a in ((x-origin) % q, (x-origin-w.GAP[q]) % q):
            if a in raw:
                raw[a] |= 1 << bit
    if len(kept) == len(domain):
        return kept, raw, None
    tags, image = project(domain, kept, inputs.hits[j], holes, raw, rule.reject_bits)
    return kept, tags, image


class Volume:
    """Count complete phase vectors under the ideal pre-dominance rule."""

    def __init__(self, early, right):
        self.early = adaptive.Volume(early)
        self.extra = adaptive.Volume(tuple(q for q in right if q not in early))
        self.size = self.early.avoid(())*self.extra.avoid(())

    def avoid(self, points):
        b = tuple(x for x in points if x in self.right)
        if b not in self.cache:
            self.cache[b] = self.extra.avoid(b)
        return self.early.avoid(points)*self.cache[b]

    def count(self, rule):
        # A final sequence of B cells without any later A can never reject.
        chain = rule.chain[:rule.reject_bits.bit_length()]
        self.right = {x for bit, x in enumerate(chain) if not rule.reject_bits & (1 << bit)}
        self.cache = {(): self.extra.avoid(())}
        return adaptive.count(adaptive.Selector(chain, rule.left, rule.reject_bits), self)[0]
