"""L4 inputs: features available at t=0, when an account is opened.

This is the identity half of the seam. Everything here is knowable at the moment
of application -- no behaviour, because there is none yet. That constraint is
what makes the layer useful: it scores an account before it has done anything,
which is the only way to catch a ring before it acts.

Three families:

* **Verification signals** -- what a vendor reports, plus the four measured
  GAN-artifact statistics from ``biohash/artifacts.py``.
* **Classic synthetic-identity tells** -- credit-file age inconsistent with
  declared age, thin file, mail-drop address, generated-looking email handle.
* **Graph features at t=0** -- how many other applicants share this device,
  address, phone; how many near-duplicate tags; whether the shared
  infrastructure crosses institutions.

**Fairness note.** Thin-file customers are disproportionately young, migrant or
low-income and are *legitimately* thin-file, so ``credit_file_age_months`` alone
must never drive a decline. It is included as a ratio against declared age --
the tell is the *inconsistency*, a 45-year-old with a four-month file, not
youth. The metrics report breaks out decline rates on the thin-file cohort for
exactly this reason.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import chain

from contracts.schemas import OnboardingEvent
from detect.graph.entity_res import NEAR_DUPLICATE_THRESHOLDS


def _handle_shape_stats(events: list[OnboardingEvent]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for ev in events:
        counts[ev.email_handle_shape] += 1
    return counts


def _token_counts(events: list[OnboardingEvent]) -> dict[str, dict[str, int]]:
    fields = ("device_id", "address_token", "phone_token", "dob_token", "ip_id")
    out: dict[str, dict[str, int]] = {f: defaultdict(int) for f in fields}
    for ev in events:
        for f in fields:
            out[f][getattr(ev, f)] += 1
    return out


def _name_keys(ev: OnboardingEvent) -> tuple[str, str]:
    return f"dob:{ev.dob_token}", f"phone:{ev.phone_token}"


def _name_variety(events: list[OnboardingEvent]) -> dict[str, Counter]:
    """Names seen alongside each DOB and phone token -- the recombination tell.

    A count per name rather than a set, so that removing one application can
    tell whether another still carries the same name. ``len()`` is still the
    number of distinct names.
    """
    out: dict[str, Counter] = defaultdict(Counter)
    for ev in events:
        for key in _name_keys(ev):
            out[key][ev.name_token] += 1
    return out


class OnboardingFeatureBuilder:
    """Builds t=0 feature rows for a cohort of applications.

    Population statistics (how many share a device, how common a handle shape
    is) are computed across the cohort passed in. In serving this is the
    institution's existing book; here it is the scenario.

    The constructor computes everything in one pass (what training uses).
    ``add()`` then updates the statistics for one new or resubmitted
    application without recomputing the rest, so serving does not redo the
    O(n^2) tag comparison per request. Both paths must produce identical rows;
    ``tests/test_pipeline.py`` checks this against a full rebuild.
    """

    def __init__(self, events: list[OnboardingEvent]) -> None:
        # A copy: ``add()`` mutates this list, and must not mutate the caller's.
        self.events = list(events)
        self._handle_counts = _handle_shape_stats(self.events)
        self._tokens = _token_counts(self.events)
        self._names = _name_variety(self.events)
        #: attr -> identity -> identities it is a near-duplicate of. Kept so a
        #: resubmission can undo its old links.
        self._tag_links: dict[str, dict[str, set[str]]] = {
            attr: defaultdict(set) for attr in NEAR_DUPLICATE_THRESHOLDS
        }
        self._tag_neighbours = self._count_tag_neighbours(self.events)
        #: Lookup tables for ``add()``; built on first use (training never needs them).
        self._incremental_ready = False

    def _count_tag_neighbours(self, events: list[OnboardingEvent]) -> dict[str, dict[str, int]]:
        """How many other applicants each identity is tag-near-duplicate with.

        Uses the same exact-overlap path and per-attribute thresholds as entity
        resolution, so the feature and the graph edge cannot disagree.
        """
        from detect.graph.entity_res import near_duplicate_tag_links

        out: dict[str, dict[str, int]] = {
            attr: defaultdict(int) for attr in NEAR_DUPLICATE_THRESHOLDS
        }
        for attr in NEAR_DUPLICATE_THRESHOLDS:
            for link in near_duplicate_tag_links(events, attr):
                out[attr][link.left] += 1
                out[attr][link.right] += 1
                self._tag_links[attr][link.left].add(link.right)
                self._tag_links[attr][link.right].add(link.left)
        return out

    # -- incremental updates ----------------------------------------------

    def prepare_updates(self) -> None:
        """Build the lookup tables ``add()`` needs. Call at startup to keep
        the cost off the first request; ``add()`` calls it otherwise.

        For each tag attribute: which applicants' tags contain each tag index
        (``_postings``), and each tag's size. A new tag's overlap with every
        applicant is then a count over ~200 short lists, not a pass over all
        pairs. Rows are numbered in arrival order; a resubmitted identity's old
        row is marked dead rather than removed.
        """
        if self._incremental_ready:
            return
        self._pos: dict[str, int] = {ev.identity_id: i for i, ev in enumerate(self.events)}
        self._row_identity: list[str] = [ev.identity_id for ev in self.events]
        self._row_of: dict[str, int] = dict(self._pos)
        self._alive = bytearray(b"\x01" * len(self.events))
        self._postings: dict[str, dict[int, list[int]]] = {}
        self._sizes: dict[str, list[int]] = {}
        for attr in NEAR_DUPLICATE_THRESHOLDS:
            postings: dict[int, list[int]] = defaultdict(list)
            sizes: list[int] = []
            for row, ev in enumerate(self.events):
                indices = getattr(ev, attr).indices
                sizes.append(len(indices))
                for i in indices:
                    postings[i].append(row)
            self._postings[attr] = postings
            self._sizes[attr] = sizes
        self._incremental_ready = True

    def add(self, ev: OnboardingEvent) -> None:
        """Add one application, or replace the identity's earlier one.

        Assumes one application per identity, as in the scenario and the
        scorer's book.
        """
        self.prepare_updates()
        pos = self._pos.get(ev.identity_id)
        if pos is None:
            self._pos[ev.identity_id] = len(self.events)
            self.events.append(ev)
        else:
            self._remove_counts(self.events[pos])
            self.events[pos] = ev
        self._add_counts(ev)
        self._link_tags(ev)

    def _add_counts(self, ev: OnboardingEvent) -> None:
        self._handle_counts[ev.email_handle_shape] += 1
        for field, counts in self._tokens.items():
            counts[getattr(ev, field)] += 1
        for key in _name_keys(ev):
            self._names[key][ev.name_token] += 1

    def _remove_counts(self, old: OnboardingEvent) -> None:
        """Undo everything ``old`` contributed, before its replacement is added."""
        _decrement(self._handle_counts, old.email_handle_shape)
        for field, counts in self._tokens.items():
            _decrement(counts, getattr(old, field))
        for key in _name_keys(old):
            _decrement(self._names[key], old.name_token)
            if not self._names[key]:
                del self._names[key]

        ident = old.identity_id
        self._alive[self._row_of[ident]] = 0
        for attr, links in self._tag_links.items():
            for nb in links.pop(ident, ()):
                links[nb].discard(ident)
                _decrement(self._tag_neighbours[attr], nb)
            self._tag_neighbours[attr].pop(ident, None)

    def _link_tags(self, ev: OnboardingEvent) -> None:
        """Compare ``ev``'s tags with every live applicant, then index them.

        Same overlap measure, thresholds and number types as
        ``near_duplicate_tag_links``, so the two cannot round differently.
        """
        import numpy as np

        row = len(self._row_identity)
        # A copy, not a view: a live view would stop the bytearray growing below.
        alive = np.frombuffer(bytes(self._alive), dtype=bool)
        ident = ev.identity_id
        for attr, threshold in NEAR_DUPLICATE_THRESHOLDS.items():
            indices = getattr(ev, attr).indices
            postings = self._postings[attr]
            hits = [postings[i] for i in indices if i in postings]
            if hits and row:
                flat = np.fromiter(chain.from_iterable(hits), dtype=np.int64)
                inter = np.bincount(flat, minlength=row).astype(np.float32)
                sizes = np.asarray(self._sizes[attr], dtype=np.int32)
                union = np.int32(len(indices)) + sizes - inter
                with np.errstate(divide="ignore", invalid="ignore"):
                    jac = np.where(union > 0, inter / union, 0.0)
                for j in np.nonzero(alive & (jac >= threshold))[0]:
                    nb = self._row_identity[int(j)]
                    self._tag_links[attr][ident].add(nb)
                    self._tag_links[attr][nb].add(ident)
                    self._tag_neighbours[attr][nb] += 1
                    self._tag_neighbours[attr][ident] += 1

            for i in indices:
                postings.setdefault(i, []).append(row)
            self._sizes[attr].append(len(indices))

        self._row_identity.append(ident)
        self._row_of[ident] = row
        self._alive.append(1)

    def row(self, ev: OnboardingEvent) -> dict[str, float]:
        s = ev.signals
        f: dict[str, float] = {
            # Vendor verification signals
            "template_match_score": s.template_match_score,
            "exif_consistency": s.exif_consistency,
            "liveness_score": s.liveness_score,
            # Measured generative-image statistics
            "spectral_peak_ratio": s.spectral_peak_ratio,
            "residual_kurtosis": s.residual_kurtosis,
            "color_corr_anomaly": s.color_corr_anomaly,
            "saturation_clip_ratio": s.saturation_clip_ratio,
        }

        # -- classic synthetic-identity tells ------------------------------
        plausible_months = max(1, (ev.declared_age - 18) * 12)
        f["credit_file_age_months"] = float(ev.credit_file_age_months)
        # The tell is the inconsistency, not youth. A 45-year-old with a
        # four-month credit file is odd; a 19-year-old with one is normal.
        f["credit_age_ratio"] = float(ev.credit_file_age_months) / plausible_months
        f["declared_age"] = float(ev.declared_age)
        f["is_thin_file"] = float(ev.credit_file_age_months < 12)

        f["address_shared_count"] = float(ev.address_shared_count)
        f["email_shape_frequency"] = float(self._handle_counts.get(ev.email_handle_shape, 1))

        for field in ("device_id", "address_token", "phone_token", "dob_token", "ip_id"):
            f[f"shared_{field}_count"] = float(self._tokens[field][getattr(ev, field)])

        # PII recombination: one person's details under more than one name.
        f["dob_name_variety"] = float(len(self._names[f"dob:{ev.dob_token}"]))
        f["phone_name_variety"] = float(len(self._names[f"phone:{ev.phone_token}"]))

        # -- tag neighbourhood --------------------------------------------
        for attr in NEAR_DUPLICATE_THRESHOLDS:
            f[f"near_dup_{attr}_count"] = float(self._tag_neighbours[attr].get(ev.identity_id, 0))

        f["tag_sparsity"] = ev.face_tag.sparsity
        return f

    def build(self) -> tuple[list[str], list[dict[str, float]]]:
        rows = [self.row(ev) for ev in self.events]
        names = sorted(rows[0].keys()) if rows else []
        return names, rows


def _decrement(counts: dict, key) -> None:
    """Lower a tally by one, dropping it at zero so lookups fall back as if unseen."""
    counts[key] -= 1
    if counts[key] <= 0:
        del counts[key]


def feature_names(events: list[OnboardingEvent]) -> list[str]:
    return OnboardingFeatureBuilder(events[:1]).build()[0] if events else []
